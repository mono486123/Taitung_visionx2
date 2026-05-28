import cv2
import json
import os

# 設定檔名稱
CONFIG_FILE = "config.json"
stream_url = "https://trafficvideo.ttcpb.gov.tw/7847ac3c"#https://cctvatis1.ntpc.gov.tw/hls/C000012/live.m3u8
points = []

def click_event(event, x, y, flags, params):
    global points, img
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.line(img, tuple(points[-2]), tuple(points[-1]), (255, 0, 0), 2)
        cv2.imshow("ROI Setup", img)
        
        if len(points) == 4:
            cv2.line(img, tuple(points[3]), tuple(points[0]), (255, 0, 0), 2)
            cv2.imshow("ROI Setup", img)
            
            # 儲存到 JSON
            config_data = {
                "camera_name": "Taitung_Intersection_01",
                "stream_url": stream_url,
                "roi_points": points,
                "threshold_seconds": 3.0
            }
            with open(CONFIG_FILE, 'w') as f:
                json.dump(config_data, f, indent=4)
            
            print(f"\n[成功] 座標已存入 {CONFIG_FILE}")
            print("請按任意鍵退出...")

cap = cv2.VideoCapture(stream_url)
ret, img = cap.read()

if ret:
    cv2.imshow("ROI Setup", img)
    cv2.setMouseCallback("ROI Setup", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
