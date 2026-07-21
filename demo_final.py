import os
import cv2
import math
import time
import numpy as np
import mediapipe as mp

# 關閉 oneDNN 警告與 TensorFlow 的偵錯 log
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 宣告新版 MediaPipe Tasks 模組
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 全域變數：用來儲存最新一訊框的偵測結果
latest_result = None

# 【新版核心】非同步偵測回呼函式 (當 MediaPipe 算完手勢後會自動觸發此執行緒)
def print_result(result: mp.tasks.vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result

# 2D 向量夾角計算
def vector_2d_angle(v1, v2):
    v1_x, v1_y = v1[0], v1[1]
    v2_x, v2_y = v2[0], v2[1]
    try:
        dot_product = v1_x * v2_x + v1_y * v2_y
        norm_v1 = (v1_x ** 2 + v1_y ** 2) ** 0.5
        norm_v2 = (v2_x ** 2 + v2_y ** 2) ** 0.5
        cos_angle = dot_product / (norm_v1 * norm_v2)
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return math.degrees(math.acos(cos_angle))
    except:
        return 180.0

# 手指角度計算 (融合原邏輯)
def hand_angle(hand_):
    angle_list = []
    # 大拇指
    angle_list.append(vector_2d_angle(
        (hand_[2][0] - hand_[3][0], hand_[2][1] - hand_[3][1]),
        (hand_[3][0] - hand_[4][0], hand_[3][1] - hand_[4][1])
    ))
    # 食指、中指、無名指、小指
    finger_indices = [(0, 6, 7, 8), (0, 10, 11, 12), (0, 14, 15, 16), (0, 18, 19, 20)]
    for idx in finger_indices:
        angle_list.append(vector_2d_angle(
            (hand_[idx[0]][0] - hand_[idx[1]][0], hand_[idx[0]][1] - hand_[idx[1]][1]),
            (hand_[idx[2]][0] - hand_[idx[3]][0], hand_[idx[2]][1] - hand_[idx[3]][1])
        ))
    return angle_list

# 手勢名稱對應
def hand_pos(finger_angle):
    f1, f2, f3, f4, f5 = finger_angle
    thumb_straight = f1 < 40 
    f2_s, f3_s, f4_s, f5_s = f2 < 50, f3 < 50, f4 < 50, f5 < 50

    if not thumb_straight and f2_s and not f3_s and not f4_s and not f5_s: return '1'
    elif not thumb_straight and not f2_s and f3_s and not f4_s and not f5_s: return 'no!!!'
    elif thumb_straight and f2_s and not f3_s and not f4_s and f5_s: return 'ROCK!'
    elif not thumb_straight and not f2_s and not f3_s and not f4_s and not f5_s: return '0'
    elif not thumb_straight and not f2_s and not f3_s and not f4_s and f5_s: return 'pink'
    elif not thumb_straight and f2_s and f3_s and not f4_s and not f5_s: return '2'
    elif not thumb_straight and not f2_s and f3_s and f4_s and f5_s: return 'ok'
    elif thumb_straight and not f2_s and f3_s and f4_s and f5_s: return 'ok'
    elif not thumb_straight and f2_s and f3_s and f4_s and not f5_s: return '3'
    elif not thumb_straight and f2_s and f3_s and f4_s and f5_s: return '4'
    elif thumb_straight and f2_s and f3_s and f4_s and f5_s: return '5'
    elif thumb_straight and not f2_s and not f3_s and not f4_s and f5_s: return '6'
    elif thumb_straight and f2_s and not f3_s and not f4_s and not f5_s: return '7'
    elif thumb_straight and f2_s and f3_s and not f4_s and not f5_s: return '8'
    elif thumb_straight and f2_s and f3_s and f4_s and not f5_s: return '9'
    return ''

# 自動抓取 py 檔案同目錄下的模型檔
model_path = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
if not os.path.exists(model_path):
    print(f"【錯誤】找不到模型檔案！請下載 hand_landmarker.task 並移至：\n{model_path}")
    exit()

# 配置新版 Tasks 參數 (設定為 LIVE_STREAM 即時串流模式)
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result,
    num_hands=2
)

cap = cv2.VideoCapture(0)
w, h = 700, 500

# 啟動新版偵測引擎
with HandLandmarker.create_from_options(options) as landmarker:
    if not cap.isOpened():
        print("無法開啟攝影機")
        exit()

    while True:
        ret, img = cap.read()
        if not ret:
            print("無法接收影像")
            break

        img = cv2.resize(img, (w, h))
        # 轉換為新版所需的 mp.Image 格式
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # 產生精準的時間戳記 (LIVE_STREAM 模式強制要求)
        timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, timestamp_ms)

        # 如果背景執行緒有成功回傳最新偵測資料
        if latest_result and latest_result.hand_landmarks:
            for hand_landmarks in latest_result.hand_landmarks:
                finger_points = []
                fx, fy = [], []
                
                # 讀取 21 個手部關節點
                for landmark in hand_landmarks:
                    x = landmark.x * w
                    y = landmark.y * h
                    finger_points.append((x, y))
                    fx.append(int(x))
                    fy.append(int(y))
                    
                    # 畫出關節小綠點
                    cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), -1)

                if finger_points:
                    finger_angle = hand_angle(finger_points)
                    text = hand_pos(finger_angle)

                    if text == 'no!!!':
                        # 比中指時觸發馬賽克安全防禦機制
                        x_max, y_max = min(max(fx) + 20, w), min(max(fy) + 20, h)
                        x_min, y_min = max(min(fx) - 20, 0), max(min(fy) - 20, 0)
                        
                        mosaic_w, mosaic_h = x_max - x_min, y_max - y_min
                        if mosaic_w > 0 and mosaic_h > 0:
                            mosaic = img[y_min:y_max, x_min:x_max]
                            mosaic = cv2.resize(mosaic, (10, 12), interpolation=cv2.INTER_LINEAR)
                            mosaic = cv2.resize(mosaic, (mosaic_w, mosaic_h), interpolation=cv2.INTER_NEAREST)
                            img[y_min:y_max, x_min:x_max] = mosaic
                    elif text != '':
                        cv2.putText(img, text, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5, cv2.LINE_AA)

        cv2.imshow('Joyous Hand_pos (2026 Tasks API)', img)
        if cv2.waitKey(5) == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()