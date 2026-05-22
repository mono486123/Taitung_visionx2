cmake_minimum_required(VERSION 3.10)
project(TaitungVisionC)

# 核心優化 1：啟用 C++17 標準以完整支援最新 ONNX Runtime 智慧指標
set(CMAKE_CXX_STANDARD 17)

# 核心優化 2：啟用最高級 Release 模式，附加 -O3 數學優化與 -march=native 硬體架喚客製加速
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")

# 1. 尋找並引入系統 OpenCV 影像庫
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# 2. 精準引入本機 ONNX Runtime 標頭檔與函式庫路徑
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime/include)
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime/lib)

# 3. 宣告要編譯的執行檔目標與原始碼
add_executable(taitung_monitor_c main.cpp)

# 4. 強制綁定連結鏈：將 OpenCV、ONNX、Mosquitto MQTT 實體庫緊密結合
target_link_libraries(taitung_monitor_c ${OpenCV_LIBS} onnxruntime mosquitto)
