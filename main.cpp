#include <iostream>
#include <vector>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <cstring>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include "onnxruntime_cxx_api.h"
#include <mosquitto.h>          // 需安裝：sudo apt install libmosquitto-dev

// ══════════════════════════════════════════════
// 全域設定
// ══════════════════════════════════════════════
const std::string STREAM_URL     = "https://trafficvideo.ttcpb.gov.tw/9e79f5d0";
const std::string MQTT_BROKER    = "broker.emqx.io";
const std::string MQTT_TOPIC     = "taitung/vision/alert";
const int         MQTT_PORT      = 1883;

// ── 偵測參數（降低門檻 + 放寬 NMS 讓密集車輛都能過）──
const float  CONF_THRESHOLD = 0.20f;   // 從 0.35 → 0.20（靜態/遠距車輛）
const float  NMS_THRESHOLD  = 0.50f;   // 從 0.45 → 0.50（密集場景保留更多框）
const double ALERT_DELAY    = 3.0;

// ── ROI（原始影像座標，不需要自己縮放）──
const std::vector<cv::Point> ROI_POINTS = {
    {239,180}, {328,198}, {285,275}, {158,257}
};

// ══════════════════════════════════════════════
// 工具函式
// ══════════════════════════════════════════════
std::string nowStr() {
    auto t  = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    auto tm = *std::localtime(&t);
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

std::string getClassName(int id) {
    switch (id) {
        case 0: return "Person";
        case 2: return "Car";
        case 3: return "Moto";
        case 5: return "Bus";
        case 7: return "Truck";
        default: return "?";
    }
}

// 底部中心點判定（對車輛比用幾何中心更準）
bool isCenterInROI(const cv::Rect& box, const std::vector<cv::Point>& roi) {
    cv::Point pt(box.x + box.width / 2, box.y + box.height);
    return cv::pointPolygonTest(roi, pt, false) >= 0;
}

struct Detection {
    cv::Rect box;
    float    confidence;
    int      classId;
};

// ══════════════════════════════════════════════
// MQTT
// ══════════════════════════════════════════════
void on_connect(struct mosquitto* /*m*/, void* /*u*/, int rc) {
    if (rc == 0)
        std::cout << "[MQTT] ✅ 成功連線至 " << MQTT_BROKER << std::endl;
    else
        std::cerr << "[MQTT] ❌ 連線失敗 rc=" << rc << "，離線模式繼續執行" << std::endl;
}

void on_publish(struct mosquitto* /*m*/, void* /*u*/, int mid) {
    std::cout << "[MQTT] 📤 訊息送出 mid=" << mid << std::endl;
}

struct mosquitto* initMqtt() {
    mosquitto_lib_init();
    struct mosquitto* mosq = mosquitto_new("YoloMonitorCPP", true, nullptr);
    if (!mosq) {
        std::cerr << "[MQTT] 建立 client 失敗，離線模式執行" << std::endl;
        return nullptr;
    }
    mosquitto_connect_callback_set(mosq, on_connect);
    mosquitto_publish_callback_set(mosq, on_publish);

    if (mosquitto_connect(mosq, MQTT_BROKER.c_str(), MQTT_PORT, 60) != MOSQ_ERR_SUCCESS) {
        std::cerr << "[MQTT] 無法連線至 Broker，離線模式執行" << std::endl;
        mosquitto_destroy(mosq);
        return nullptr;
    }
    mosquitto_loop_start(mosq);   // 背景執行緒處理網路 I/O
    return mosq;
}

void sendMqttAlert(struct mosquitto* mosq, bool trigger) {
    std::string ts      = nowStr();
    std::string status  = trigger ? "ALERT" : "CLEAR";
    std::string payload = "{\"status\":\"" + status + "\","
                          "\"location\":\"Taitung_Intersection\","
                          "\"time\":\"" + ts + "\"}";

    std::cout << "[" << ts << "] "
              << (trigger ? "🚨 [MQTT] 警報觸發！" : "✅ [MQTT] 警報解除。")
              << "\n    topic: " << MQTT_TOPIC
              << "\n    payload: " << payload << std::endl;

    if (mosq) {
        int rc = mosquitto_publish(
            mosq, nullptr,
            MQTT_TOPIC.c_str(),
            static_cast<int>(payload.size()),
            payload.c_str(),
            1,      // QoS 1：至少送達一次
            false
        );
        if (rc != MOSQ_ERR_SUCCESS)
            std::cerr << "[MQTT] publish 失敗 rc=" << rc << std::endl;
    }
}

// ══════════════════════════════════════════════
// 主程式
// ══════════════════════════════════════════════
int main() {
    // 1. MQTT 初始化
    struct mosquitto* mosq = initMqtt();

    // 2. ONNX Runtime 初始化
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "YoloMonitorC");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2);

    Ort::Session session(env, "yolo11n.onnx", session_options);

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr  = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    std::vector<const char*> input_names  = { input_name_ptr.get() };
    std::vector<const char*> output_names = { output_name_ptr.get() };

    // 3. 開啟串流
    cv::VideoCapture cap(STREAM_URL);
    if (!cap.isOpened()) {
        std::cerr << "[錯誤] 無法讀取串流！" << std::endl;
        if (mosq) { mosquitto_loop_stop(mosq, true); mosquitto_destroy(mosq); }
        mosquitto_lib_cleanup();
        return -1;
    }
    std::cout << "[系統] C++ 智慧監控引擎啟動，ROI 點數=" << ROI_POINTS.size() << std::endl;

    // 狀態機
    bool   is_occupied    = false;
    bool   is_alert_sent  = false;
    bool   has_start_time = false;
    std::chrono::steady_clock::time_point alert_start;

    // 亮度自適應
    cv::Mat frame, gray, adjusted;
    double  current_alpha   = 1.0;
    int     current_beta    = 0;
    auto    last_brightness_check = std::chrono::steady_clock::now();

    int frame_count = 0;

    while (cap.read(frame)) {
        ++frame_count;

        // 丟幀（降低 HLS 延遲）
        for (int i = 0; i < 3; ++i) cap.grab();

        auto now = std::chrono::steady_clock::now();

        // ── 亮度自適應（每 2 秒，並印出 log 方便確認是否有效）──
        if (std::chrono::duration<double>(now - last_brightness_check).count() > 2.0) {
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            double brightness = cv::mean(gray)[0];

            double old_alpha = current_alpha;
            if      (brightness < 60)  { current_alpha = 1.8; current_beta = 50; }
            else if (brightness < 120) { current_alpha = 1.3; current_beta = 20; }
            else                       { current_alpha = 1.0; current_beta =  0; }

            // 只在參數改變時印出，避免刷屏
            if (current_alpha != old_alpha)
                std::cout << "[亮度] 偵測=" << (int)brightness
                          << "  alpha=" << current_alpha
                          << "  beta="  << current_beta << std::endl;

            last_brightness_check = now;
        }

        // ── 套用亮度增強 ──
        frame.convertTo(adjusted, -1, current_alpha, current_beta);

        // ── YOLO 前處理：正確的 HWC→CHW memcpy ──
        cv::Mat resized;
        cv::resize(adjusted, resized, cv::Size(640, 640));
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

        std::vector<float> input_tensor_values(1 * 3 * 640 * 640);
        {
            std::vector<cv::Mat> ch(3);
            cv::split(resized, ch);
            for (int c = 0; c < 3; ++c)
                std::memcpy(&input_tensor_values[c * 640 * 640],
                            ch[c].data, 640 * 640 * sizeof(float));
        }

        std::vector<int64_t> input_shape = {1, 3, 640, 640};
        auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_tensor_values.data(), input_tensor_values.size(),
            input_shape.data(), input_shape.size()
        );

        // ── 推論 ──
        auto outputs    = session.Run(Ort::RunOptions{nullptr},
                                      input_names.data(), &input_tensor, 1,
                                      output_names.data(), 1);
        float* out_data = outputs[0].GetTensorMutableData<float>();
        int    cols     = static_cast<int>(outputs[0].GetTensorTypeAndShapeInfo().GetShape()[2]);

        // ── 解析輸出 ──
        float orig_w = static_cast<float>(frame.cols);
        float orig_h = static_cast<float>(frame.rows);
        const std::vector<int> target_ids = {0, 2, 3, 5, 7};

        std::vector<cv::Rect> bboxes;
        std::vector<float>    confidences;
        std::vector<int>      class_ids;

        for (int i = 0; i < cols; ++i) {
            float max_score = 0.0f;
            int   class_id  = -1;
            for (int id : target_ids) {
                float s = out_data[(4 + id) * cols + i];
                if (s > max_score) { max_score = s; class_id = id; }
            }
            if (max_score <= CONF_THRESHOLD) continue;

            float xc = out_data[0 * cols + i];
            float yc = out_data[1 * cols + i];
            float w  = out_data[2 * cols + i];
            float h  = out_data[3 * cols + i];

            int x  = std::max(0, std::min((int)((xc - w/2)/640*orig_w), frame.cols-1));
            int y  = std::max(0, std::min((int)((yc - h/2)/640*orig_h), frame.rows-1));
            int bw = std::min((int)(w/640*orig_w), frame.cols - x);
            int bh = std::min((int)(h/640*orig_h), frame.rows - y);

            if (bw > 5 && bh > 5) {
                bboxes.push_back({x, y, bw, bh});
                confidences.push_back(max_score);
                class_ids.push_back(class_id);
            }
        }

        // ── NMS ──
        std::vector<int> indices;
        cv::dnn::NMSBoxes(bboxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD, indices);

        // ── 侵入判定 ──
        is_occupied = false;
        std::vector<Detection> final_detections;
        int roi_count = 0;

        for (int idx : indices) {
            Detection d = {bboxes[idx], confidences[idx], class_ids[idx]};
            final_detections.push_back(d);
            if (isCenterInROI(d.box, ROI_POINTS)) {
                is_occupied = true;
                ++roi_count;
            }
        }

        // 每 100 幀印一次偵測統計，方便確認模型有在跑
        if (frame_count % 100 == 0) {
            std::cout << "[偵測] frame=" << frame_count
                      << "  總框=" << final_detections.size()
                      << "  ROI內=" << roi_count
                      << "  alpha=" << current_alpha << std::endl;
        }

        // ── 狀態機 + MQTT ──
        cv::Scalar  roi_color    = cv::Scalar(0, 255, 0);
        std::string status_label = "CLEAR";

        if (is_occupied) {
            if (!has_start_time) {
                alert_start    = std::chrono::steady_clock::now();
                has_start_time = true;
                std::cout << "[" << nowStr() << "] 🟡 物件進入待轉區，開始計時..." << std::endl;
            }

            double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - alert_start).count();

            if (elapsed >= ALERT_DELAY) {
                roi_color    = cv::Scalar(0, 0, 255);
                status_label = "ALERT";
                if (!is_alert_sent) {
                    sendMqttAlert(mosq, true);
                    is_alert_sent = true;
                }
            } else {
                roi_color    = cv::Scalar(0, 255, 255);
                status_label = "WAITING " + std::to_string((int)(ALERT_DELAY - elapsed) + 1) + "s";
            }
        } else {
            if (has_start_time)
                std::cout << "[" << nowStr() << "] 🟢 物件離開待轉區" << std::endl;
            has_start_time = false;
            if (is_alert_sent) {
                sendMqttAlert(mosq, false);
                is_alert_sent = false;
            }
        }

        // ── UI 繪製 ──
        // ROI 多邊形
        cv::polylines(frame, std::vector<std::vector<cv::Point>>{ROI_POINTS}, true, roi_color, 3);

        // 狀態文字（左上）
        cv::putText(frame, status_label, {50, 55},
                    cv::FONT_HERSHEY_SIMPLEX, 1.2, roi_color, 2);

        // 偵測框
        for (const auto& d : final_detections) {
            bool       inROI = isCenterInROI(d.box, ROI_POINTS);
            cv::Scalar col   = inROI ? roi_color : cv::Scalar(200, 200, 200); // 灰白=ROI外
            cv::rectangle(frame, d.box, col, 2);
            std::string lbl = getClassName(d.classId)
                            + " " + std::to_string((int)(d.confidence * 100)) + "%";
            cv::putText(frame, lbl, {d.box.x, std::max(d.box.y - 5, 0)},
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 1);
        }

        // 右下角小字：偵測數量
        std::string info = "Det:" + std::to_string(final_detections.size())
                         + " ROI:" + std::to_string(roi_count);
        cv::putText(frame, info,
                    {frame.cols - 200, frame.rows - 15},
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200,200,200), 1);

        try {
            cv::imshow("Taitung C++ Monitor", frame);
            if (cv::waitKey(1) == 'q') break;
        } catch (...) {}
    }

    // 清理
    cap.release();
    cv::destroyAllWindows();
    if (mosq) {
        mosquitto_loop_stop(mosq, true);
        mosquitto_destroy(mosq);
    }
    mosquitto_lib_cleanup();
    return 0;
}
