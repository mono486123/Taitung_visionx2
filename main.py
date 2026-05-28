import cv2
import numpy as np
import json
import time
import paho.mqtt.client as mqtt
from boxmot.trackers.bytetrack.bytetrack import ByteTrack
import threading
from queue import Queue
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

# 將原來的 TARGET_CLASSES 改為：
TARGET_CLASSES = { 2: 'car', 3: 'motorcycle'}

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
    """純 ONNX 局部特寫推論類別，整合 Letterbox 補邊防變形技術，專殺微小/背光機車"""
    def __init__(self, onnx_path):
        import onnxruntime as ort
        # 💡 優先啟用 NVIDIA GPU 加速，若失敗則自動退回 CPU
        self.session = ort.InferenceSession(
            onnx_path, 
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
    def detect(self, frame, roi_points, conf_threshold=0.15, iou_threshold=0.6):
        fh, fw = frame.shape[:2]
        rx, ry, rw, rh = cv2.boundingRect(roi_points)
        
        # 1. 抓取 ROI 周圍環境邊緣 (Padding)，保留上下文脈絡
        padding = 40
        x1_crop = max(0, rx - padding)
        y1_crop = max(0, ry - padding)
        x2_crop = min(fw, rx + rw + padding)
        y2_crop = min(fh, ry + rh + padding)
        
        crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]
        ch, cw = crop.shape[:2]
        if ch == 0 or cw == 0:
            return []
            
        # 2. Letterbox 技術：建立正方形黑底畫布，將裁切圖置中，徹底根治拉伸變形
        max_dim = max(ch, cw)
        canvas = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)
        dx = (max_dim - cw) // 2
        dy = (max_dim - ch) // 2
        canvas[dy:dy+ch, dx:dx+cw] = crop
        
        # 3. 縮放至 640x640 送入 ONNX 引擎
        blob = cv2.resize(canvas, (640, 640))
        blob = blob[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        outputs = self.session.run(None, {self.input_name: blob})
        output = np.squeeze(outputs[0])  # 矩陣形狀 (84, 8400)
        
        boxes = output[:4, :].T          
        scores = output[4:, :].T         
        
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        # 向量化過濾門檻
        mask = (confidences >= conf_threshold) & np.isin(class_ids, list(TARGET_CLASSES.keys()))
        
        filtered_boxes = boxes[mask]
        filtered_confs = confidences[mask]
        filtered_ids = class_ids[mask]
        
        nms_boxes = []
        confidences_list = []
        class_ids_list = []
        
        # 4. 座標逆向還原：從 640x640 -> 正方形畫布 -> 裁切圖 -> 原始 1080p 大圖
        for box, conf, cls_id in zip(filtered_boxes, filtered_confs, filtered_ids):
            xc, yc, bw, bh = box
            
            # 還原至 max_dim 畫布
            x1_cv = (xc - bw / 2) / 640 * max_dim
            y1_cv = (yc - bh / 2) / 640 * max_dim
            x2_cv = (xc + bw / 2) / 640 * max_dim
            y2_cv = (yc + bh / 2) / 640 * max_dim
            
            # 扣除黑邊偏移量並加上大圖座標偏移
            x1_orig = int(x1_cv - dx + x1_crop)
            y1_orig = int(y1_cv - dy + y1_crop)
            x2_orig = int(x2_cv - dx + x1_crop)
            y2_orig = int(y2_cv - dy + y1_crop)
            
            # 邊界安全防護
            x1_orig = max(0, min(fw, x1_orig))
            y1_orig = max(0, min(fh, y1_orig))
            x2_orig = max(0, min(fw, x2_orig))
            y2_orig = max(0, min(fh, y2_orig))
            
            nms_boxes.append([x1_orig, y1_orig, x2_orig - x1_orig, y2_orig - y1_orig])
            confidences_list.append(float(conf))
            class_ids_list.append(int(cls_id))
            
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences_list, conf_threshold, iou_threshold)
        
        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, bw, bh = nms_boxes[i]
                detections.append(([x, y, x + bw, y + bh], confidences_list[i], class_ids_list[i]))
                
        return detections





        
def box_center_in_roi(box_xyxy, points: np.ndarray) -> bool:
    x1, y1, x2, y2 = box_xyxy
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return cv2.pointPolygonTest(points, (cx, cy), False) >= 0




class VideoStream:
    def __init__(self, cap):
        self.cap = cap
        self.queue = Queue(maxsize=3)  # 限制緩衝區大小，防止記憶體暴漲
        self.stopped = False

    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                break
            
            # 如果佇列滿了，彈出舊的，塞入最新鮮的影格（避免堆積延遲）
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Exception:
                    pass
            self.queue.put(frame)

    def read(self):
        if self.queue.empty():
            return False, None
        return True, self.queue.get()

    def stop(self):
        self.stopped = True


# ──────────────────────────────────────────────
# 主監控迴圈
# ──────────────────────────────────────────────
def run_monitor(cap: cv2.VideoCapture, points: np.ndarray, mqtt_client: mqtt.Client):
    # ── 1. 初始化與追蹤記憶庫 ──
    ROI_POINTS = points  
    track_memory = {}  # 用 Track ID 當 Key：{track_id: {"xyxy": ..., "class_id": ..., "last_seen": ...}}
    STATIC_MEMORY_SECONDS = 5.0
    
    model = YOLONonPyTorch('yolo11n.onnx')
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    # 初始化 ByteTrack 追蹤器
    tracker = ByteTrack(
        track_thresh=0.10,   # 降低門檻捕捉低信心物件
        match_thresh=0.95,   # 提高重疊匹配度
        track_buffer=90      # 記憶緩衝拉長到 3 秒
    )
    
    stream = VideoStream(cap).start()
    time.sleep(1.0)  # 給執行緒一點時間緩衝抓圖
    
    start_time = None
    is_alert_sent = False
    ALERT_DELAY = 3.0

    while True:
        ret, frame = stream.read()
        if not ret:
            time.sleep(0.005)
            continue

        # 應用 CLAHE 解決嚴重背光與模糊
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
        l, a, b = cv2.split(lab)
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced_frame = cv2.cvtColor(limg, cv2.COLOR_Lab2BGR)
        frame = enhanced_frame

        # 進行 YOLO 原生偵測
        raw_detections = model.detect(frame, ROI_POINTS, conf_threshold=0.10, iou_threshold=0.6)    
        current_time = time.time()

        # 建立 ByteTrack 輸入格式
        bboxes_list = []
        for xyxy, conf, class_id in raw_detections:
            bboxes_list.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, class_id])
            
        # 更新 ByteTrack
        if len(bboxes_list) > 0:
            tracks = tracker.update(np.array(bboxes_list, dtype=np.float32), frame)
        else:
            tracks = tracker.update(np.empty((0, 6), dtype=np.float32), frame)

        # ── 2. 替換為整個 Track ID 記憶邏輯 ──
        # 2-1. 用 ByteTrack 的結果更新記憶庫（車輛移動時座標會被帶走，不留殘影）
        # 2-1. 用 ByteTrack 的結果更新記憶庫
        for track in tracks:
            x1, y1, x2, y2, track_id, class_id = track[:6]
            xyxy = [int(x1), int(y1), int(x2), int(y2)]
            
            # 💡 關鍵修復：如果追蹤器顯示這輛車的最新位置已經「不在」待轉區內
            # 代表它是路過開走，立刻將其從記憶庫中剔除，絕不留殘影倒數！
            if not box_center_in_roi(xyxy, ROI_POINTS):
                if int(track_id) in track_memory:
                    del track_memory[int(track_id)]
            else:
                # 還在區內，才持續更新或寫入記憶庫
                track_memory[int(track_id)] = {
                    "xyxy": xyxy,
                    "class_id": int(class_id),
                    "last_seen": current_time
                }

        # 2-2. 清除「追蹤器已確認消失」超過 5 秒的過期記憶，防止記憶體暴漲
        expired_ids = [
            tid for tid, data in track_memory.items()
            if current_time - data["last_seen"] > STATIC_MEMORY_SECONDS
        ]
        for tid in expired_ids:
            del track_memory[tid]

        # ── 3. 空間佔用判定（記憶庫查核 ＋ 原生偵測兜底） ──
        detections = []
        is_occupied = False
        
        # 3-1. 改為查記憶庫（靜止車輛 ID 持續存在 -> 持續觸發）
        for tid, data in track_memory.items():
            if box_center_in_roi(data["xyxy"], ROI_POINTS):
                is_occupied = True
                break

        # 3-2. 原生偵測補底保險（不寫入記憶庫，只當這一影格的即時補丁）
        if not is_occupied:
            for xyxy, conf, class_id in raw_detections:
                if box_center_in_roi(xyxy, ROI_POINTS):
                    is_occupied = True
                    break

        # ── 4. 畫面上顯示與視覺化整理 ──
        # 蒐集當前畫面上需要繪製的標籤框（若有 Track ID 就顯示 ID，若跟丟但判定佔用則顯示 Static）
        for track in tracks:
            x1, y1, x2, y2, track_id, class_id = track[:6]
            xyxy = [int(x1), int(y1), int(x2), int(y2)]
            if box_center_in_roi(xyxy, ROI_POINTS):
                cls_name = TARGET_CLASSES.get(int(class_id), 'unknown')
                detections.append((xyxy, f"{cls_name} #{int(track_id)}"))

        if is_occupied and len(detections) == 0:
            for tid, data in track_memory.items():
                if box_center_in_roi(data["xyxy"], ROI_POINTS):
                    cls_name = TARGET_CLASSES.get(int(data["class_id"]), 'unknown')
                    detections.append((data["xyxy"], f"{cls_name} (Static)"))

        # ── 5. 獨立的 3 秒判定與 MQTT 告警邏輯 ──
        if is_occupied:
            if start_time is None:
                start_time = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] 🟡 偵測到物件進入待轉區，開始計時...")

            elapsed = time.time() - start_time

            if elapsed >= ALERT_DELAY:
                color = (0, 0, 255)   # 🚨 紅框（觸發警報）
                if not is_alert_sent:
                    payload = {
                        "status":   "ALERT",
                        "location": "Taitung_Intersection",
                        "time":     time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    mqtt_client.publish(MQTT_TOPIC, json.dumps(payload))
                    print(f"[{time.strftime('%H:%M:%S')}] 🚨 警報觸發！已發送 MQTT")
                    is_alert_sent = True
            else:
                color = (0, 255, 255)  # 🟡 黃框（留滯中）
        else:
            if start_time is not None:
                print(f"[{time.strftime('%H:%M:%S')}] 🟢 物件離開待轉區")
            start_time = None
            color = (0, 255, 0)   # 🟢 綠框（淨空）
            if is_alert_sent:
                print(f"[{time.strftime('%H:%M:%S')}] ✅ 警報解除，區域已淨空")
                is_alert_sent = False

        # 繪製畫面
        label = "ALERT" if is_alert_sent else ("WAITING" if is_occupied else "CLEAR")
        cv2.polylines(frame, [ROI_POINTS], True, color, 3)
        cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        for (x1, y1, x2, y2), cls_name in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, cls_name, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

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
    print("[系統] 啟動純 ONNX 監控引擎 (已整合 NMS 0.8 與 ByteTrack)...")

    try:
        run_monitor(cap, ROI_POINTS, mqtt_client)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        cap.release()