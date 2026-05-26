import cv2
import numpy as np
import json
import time
import paho.mqtt.client as mqtt
from boxmot import ByteTrack
# ──────────────────────────────────────────────
# 設定載入
# ──────────────────────────────────────────────
def load_config():
    try:
        with open("config.json", "r") as f:
            data = json.load(f)
        return data["stream_url"], np.array(data["roi_points"], np.int32)
    except FileNotFoundError:
        print("錯誤：找不到 config.json")
        exit()


# ──────────────────────────────────────────────
# MQTT 初始化
# ──────────────────────────────────────────────
MQTT_BROKER = "broker.emqx.io"
MQTT_TOPIC  = "taitung/vision/alert"

# COCO 資料集的類別 ID 映射 (ONNX 輸出為 ID，需手動對應)
# 0: person, 2: car, 3: motorcycle, 5: bus, 7: truck
TARGET_CLASSES = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

def create_mqtt_client():
    client = mqtt.Client()
    try:
        client.connect(MQTT_BROKER, 1883, 60)
        client.loop_start()
        print(f"[MQTT] 成功連線至 {MQTT_BROKER}")
    except Exception:
        print("[MQTT] 連線失敗，將以離線模式繼續執行")
    return client


# ──────────────────────────────────────────────
# ONNX 模型初始化與推論工具
# ──────────────────────────────────────────────
class YOLONonPyTorch:
    """純 ONNX 推論類別，完全不依賴 PyTorch 與 ultralytics 框架"""
    def __init__(self, onnx_path):
        import onnxruntime as ort
        # 建立 ONNX 推論會話，強制使用 CPU 執行
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape  # 通常是 [1, 3, 640, 640]
        
    def preprocess(self, frame):
        """將 OpenCV 的圖片格式化為 ONNX 要求的 [1, 3, 640, 640] 浮動點數張量"""
        h, w = frame.shape[:2]
        # 縮放到 YOLO 標準尺寸
        blob = cv2.resize(frame, (640, 640))
        # BGR 轉 RGB, 歸一化到 0~1
        blob = blob[:, :, ::-1].astype(np.float32) / 255.0
        # HWC 轉 CHW (高度/寬度/通道 轉 通道/高度/寬度)
        blob = np.transpose(blob, (2, 0, 1))
        # 增加 Batch 維度 -> [1, 3, 640, 640]
        blob = np.expand_dims(blob, axis=0)
        return blob, w, h

    def detect(self, frame, conf_threshold=0.15):
        """執行推論並解析 Bounding Box"""
        blob, orig_w, orig_h = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})
        
        # 解析 YOLO11 輸出格式 [1, 84, 8400] -> [84, 8400]
        output = np.squeeze(outputs[0]) 
        
        # 轉置為 [8400, 84] 方便依序處理每個 bounding box
        output = np.transpose(output, (1, 0)) 
        
        detections = []
        
        for row in output:
            # 取得 80 個類別中信心度最高的
            classes_scores = row[4:]
            class_id = np.argmax(classes_scores)
            confidence = classes_scores[class_id]
            
            if confidence >= conf_threshold and class_id in TARGET_CLASSES:
                # 提取中心點與寬高 (比例格式)
                xc, yc, w, h = row[0], row[1], row[2], row[3]
                
                # 計算出傳統的 xyxy 座標並還原回原圖尺寸
                x1 = int((xc - w / 2) / 640 * orig_w)
                y1 = int((yc - h / 2) / 640 * orig_h)
                x2 = int((xc + w / 2) / 640 * orig_w)
                y2 = int((yc + h / 2) / 640 * orig_h)
                
                detections.append(([x1, y1, x2, y2], TARGET_CLASSES[class_id]))
                
        return detections


def box_center_in_roi(box_xyxy, points: np.ndarray) -> bool:
    """判斷 bounding box 底部中心點是否落在 ROI 多邊形內。"""
    x1, y1, x2, y2 = box_xyxy
    cx = int((x1 + x2) / 2)
    cy = int(y2)   # 底部中心對車輛/行人更準確
    return cv2.pointPolygonTest(points, (cx, cy), False) >= 0


# ──────────────────────────────────────────────
# 主監控迴圈
# ──────────────────────────────────────────────
def run_monitor(cap: cv2.VideoCapture, points: np.ndarray, mqtt_client: mqtt.Client):
    ROI_POINTS = points  
    # 核心優化：改用我們寫的純 ONNX 推論器
    model = YOLONonPyTorch('yolo11n.onnx')


    # 1. 關鍵：初始化 ByteTrack 追蹤器
    tracker = ByteTrack(
        track_thresh=0.15,  # 低於這個分數的框會進入第二階段關聯（對應你的 conf_threshold）
        match_thresh=0.8,   # 軌跡關聯門檻
        track_buffer=30,    # 物件消失後，保留幾幀（Frame）的記憶？30幀在 30fps 下等於幫你撐 1 秒
        frame_rate=30
    )
    
    start_time = None
    is_alert_sent = False
    ALERT_DELAY = 3.0

    last_check_time = 0
    current_alpha = 1.0  
    current_beta = 0     

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        # 每 2 秒重新計算一次亮度參數
        if now - last_check_time > 2.0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            
            if brightness < 60:
                current_alpha, current_beta = 1.8, 50
            elif brightness < 120:
                current_alpha, current_beta = 1.3, 20
            else:
                current_alpha, current_beta = 1.0, 0
                
            last_check_time = now
            print(f"[系統] 環境亮度偵測：{int(brightness)}，調整參數至：a={current_alpha}")
    
        # 自適應影像強化
        adjusted_frame = cv2.convertScaleAbs(frame, alpha=current_alpha, beta=current_beta)
        
        # 呼叫 ONNX 進行偵測
        raw_detections = model.detect(adjusted_frame,conf_threshold=0.15, iou_threshold=0.8)
        
        # 進行過濾：只留中心點在 ROI 內的目標
        detections = []
        is_occupied = False
        for xyxy, cls_name in raw_detections:
            if box_center_in_roi(xyxy, ROI_POINTS):
                is_occupied = True
                detections.append((xyxy, cls_name))

        # 3秒判定與 MQTT 告警邏輯
        if is_occupied:
            if start_time is None:
                start_time = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] 🟡 偵測到物件進入待轉區，開始計時...")

            elapsed = time.time() - start_time

            if elapsed >= ALERT_DELAY:
                color = (0, 0, 255)   # 紅：超時警報
                if not is_alert_sent:
                    payload = {
                        "status":   "ALERT",
                        "location": "Taitung_Intersection",
                        "time":     time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    mqtt_client.publish(MQTT_TOPIC, json.dumps(payload))
                    print(f"[{time.strftime('%H:%M:%S')}] 🚨 警報觸發！已發送 MQTT → topic: {MQTT_TOPIC}")
                    print(f"    payload: {json.dumps(payload)}")
                    is_alert_sent = True
            else:
                color = (0, 255, 255)  # 黃：有人但未達門檻
        else:
            if start_time is not None:
                print(f"[{time.strftime('%H:%M:%S')}] 🟢 物件離開待轉區")
            start_time = None
            color = (0, 255, 0)   # 綠：淨空
            if is_alert_sent:
                print(f"[{time.strftime('%H:%M:%S')}] ✅ 警報解除，區域已淨空")
                is_alert_sent = False

        # 視覺化繪製 (Docker 容器內因 headless 不會彈出視窗，但保留程式碼供單機測試)
        label = "ALERT" if is_alert_sent else ("WAITING" if is_occupied else "CLEAR")
        cv2.polylines(frame, [ROI_POINTS], True, color, 3)
        cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        for (x1, y1, x2, y2), cls_name in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, cls_name, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 這裡的 imshow 在 Docker 執行時會被自動忽略，不會報錯
        # 但在 WSL 本地測試時可以開起來看
        try:
            cv2.imshow('YOLO Smart Monitor', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        except Exception:
            pass


# ──────────────────────────────────────────────
# 程式入口
# ──────────────────────────────────────────────
if __name__ == "__main__":
    url, ROI_POINTS = load_config()
    mqtt_client = create_mqtt_client()
    cap = cv2.VideoCapture(url)
    print("[系統] 啟動純 ONNX 監控引擎...")

    try:
        run_monitor(cap, ROI_POINTS, mqtt_client)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
