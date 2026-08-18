import cv2
import time
import math
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions                                  #指定模型檔案的路徑
HandLandmarker = mp.tasks.vision.HandLandmarker                     #偵測器的核心執行類別
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions       #手部偵測器的詳細參數設定類別
RunningMode = mp.tasks.vision.RunningMode                           #設定偵測模式

# 2026 年新版 MediaPipe 標準手部骨架連線點對應表
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # 大拇指
    (0, 5), (5, 6), (6, 7), (7, 8),      # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),  # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),# 無名指
    (0, 17), (13, 17), (17, 18), (18, 19), (19, 20) # 小指與掌心
]

# 根據兩點的座標，計算向量的夾角
def vector_2d_angle(v1, v2):
    v1_x, v1_y = v1[0], v1[1]
    v2_x, v2_y = v2[0], v2[1]
    try:
        dot_product = v1_x * v2_x + v1_y * v2_y     # 計算兩向量的點積
        norm_v1 = (v1_x ** 2 + v1_y ** 2) ** 0.5    # 計算向量 v1 的長度
        norm_v2 = (v2_x ** 2 + v2_y ** 2) ** 0.5    # 計算向量 v2 的長度
        cos_angle = dot_product / (norm_v1 * norm_v2)# 計算兩向量的夾角餘弦值
        cos_angle = max(-1.0, min(1.0, cos_angle)) # 避免浮點數誤差導致 acos 報錯
        return math.degrees(math.acos(cos_angle))   # 將弧度轉換為角度
    except:
        return 180.0    # 夾角計算失敗時，回傳 180 度，表示兩向量幾乎平行或反向

# 根據 21 個關鍵點座標，計算 5 隻手指的角度
def hand_angle(hand_):
    angle_list = []
    # 大拇指
    angle_list.append(vector_2d_angle(
        (hand_[2][0] - hand_[3][0], hand_[2][1] - hand_[3][1]),     # 計算大拇指的向量
        (hand_[3][0] - hand_[4][0], hand_[3][1] - hand_[4][1])      # 計算大拇指的向量
    ))
    # 食指、中指、無名指、小指
    finger_indices = [(0, 6, 7, 8), (0, 10, 11, 12), (0, 14, 15, 16), (0, 18, 19, 20)]  # 記錄每隻手指的關鍵點索引
    for idx in finger_indices:                                                          # 遍歷每隻手指，計算其角度
        angle_list.append(vector_2d_angle(
            (hand_[idx[0]][0] - hand_[idx[1]][0], hand_[idx[0]][1] - hand_[idx[1]][1]), # 計算手指的向量
            (hand_[idx[2]][0] - hand_[idx[3]][0], hand_[idx[2]][1] - hand_[idx[3]][1])  # 計算手指的向量
        ))
    return angle_list                                                                   # 回傳 5 隻手指的角度列表

# 專門過濾並辨識 0, 2, 5 的手勢判定邏輯
def hand_pos_025(finger_angle):
    f1, f2, f3, f4, f5 = finger_angle
    
    # 判斷每隻手指是否伸直（大拇指臨界值設為 40，其餘設為 50）(填空)
    thumb_straight = f1 < 40 
    f2_straight = f2 < 50
    f3_straight = f3 < 50
    f4_straight = f4 < 50
    f5_straight = f5 < 50

    # 【手勢 0】：所有手指都捲縮（握拳）(以下填空)
    if not thumb_straight and not f2_straight and not f3_straight and not f4_straight and not f5_straight:
        return '石頭'
    # 【手勢 2】：只有食指和中指伸直（剪刀）
    elif not thumb_straight and f2_straight and f3_straight and not f4_straight and not f5_straight:
        return '剪刀'
    # 【手勢 5】：所有手指都伸直（布/全開）
    elif thumb_straight and f2_straight and f3_straight and f4_straight and f5_straight:
        return '布'
    
    return ''

# 模型檔案路徑
model_path = "C:\\Users\\user\\Documents\\Mediapipi_demo\\hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),          #指定模型檔案
    running_mode=RunningMode.VIDEO,                                 #設定運行模式為 VIDEO
    num_hands=1,                                                    #最多偵測 1 隻手
    min_hand_detection_confidence=0.5,                              #最低信心度
    min_hand_presence_confidence=0.5,                               #手部存在信心度
)

cap = cv2.VideoCapture(0)

# 設定手部偵測模型
with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # 獲取當前畫面的寬高，用來把 MediaPipe 的比例座標（0~1）還原成畫面的像素座標
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)          #將 BGR 轉換成 RGB
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        #取得當前的毫秒時間戳記，並呼叫 MediaPipe 偵測器對該視訊影格進行關鍵點偵測。
        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # 處理偵測結果
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                # 1. 還原 21 個關鍵點的像素座標
                points = []
                for landmark in hand_landmarks:
                    cx = int(landmark.x * w)
                    cy = int(landmark.y * h)
                    points.append((cx, cy))

                # 2. 繪製骨架與關節點
                if points:
                    # 畫骨架連線
                    for connection in HAND_CONNECTIONS:
                        cv2.line(frame, points[connection[0]], points[connection[1]], (255, 0, 0), 2, cv2.LINE_AA)
                    # 畫關節圓點
                    for cp in points:
                        cv2.circle(frame, cp, 5, (0, 255, 0), -1)

                    # 3. 計算手指角度並辨識手勢
                    finger_angle = hand_angle(points)
                    text = hand_pos_025(finger_angle)
                    
                    # 如果有成功辨識出手勢就把文字打在畫面上
                    if text != '':
                        cv2.putText(frame, text, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5, cv2.LINE_AA)

        cv2.imshow("Joyous img", frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quitting...")
            break

cap.release()
cv2.destroyAllWindows()