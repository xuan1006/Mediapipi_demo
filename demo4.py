import cv2
import time
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions                                  #指定模型檔案的路徑
HandLandmarker = mp.tasks.vision.HandLandmarker                     #偵測器的核心執行類別
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions       #手部偵測器的詳細參數設定類別[cite: 2]
RunningMode = mp.tasks.vision.RunningMode                           #設定偵測模式[cite: 2]

# 2026 年新版 MediaPipe 官方標準的手部骨架連線點對應表（一共有 20 條連線）
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # 大拇指
    (0, 5), (5, 6), (6, 7), (7, 8),      # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),  # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),# 無名指
    (0, 17), (13, 17), (17, 18), (18, 19), (19, 20) # 小指與掌心
]

# 把這個檔案換成你下載好的 hand_landmarker.task[cite: 2]
model_path = "C:\\Users\\user\\Documents\\Mediapipi_demo\\hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),          #告訴偵測器模型檔案放在哪裡
    running_mode=RunningMode.VIDEO,                                 #設定運行模式為 VIDEO
    num_hands=1,                                                    #限制畫面中最多只偵測 1 隻手
    min_hand_detection_confidence=0.5,                              #手部偵測的最低信心度門檻
    min_hand_presence_confidence=0.5,                               #手部存在偵測的最低信心度門檻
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

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)          #將 BGR 轉換成 RGB[cite: 2]
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        #取得當前的毫秒時間戳記，並呼叫 MediaPipe 偵測器對該視訊影格進行關鍵點偵測。
        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # 檢查是否有偵測到手部關鍵點
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                # 1. 先將 21 個點的比例座標，轉換為影像上的實際像素座標 (X, Y)
                points = []
                for landmark in hand_landmarks:
                    cx = int(landmark.x * w)
                    cy = int(landmark.y * h)
                    points.append((cx, cy))

                # 2. 根據連線表，使用 cv2.line 畫出骨架線條
                for connection in HAND_CONNECTIONS:
                    start_idx = connection[0]
                    end_idx = connection[1]
                    cv2.line(frame, points[start_idx], points[end_idx], (255, 0, 0), 2, cv2.LINE_AA) # 藍色骨架線

                # 3. 使用 cv2.circle 畫出 21 個關節圓點
                for cp in points:
                    cv2.circle(frame, cp, 5, (0, 255, 0), -1) # 綠色關節點

        # 顯示畫了關節與骨架的畫面
        cv2.imshow("Joyous img", frame)
        
        # 按 q 離開[cite: 2]
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quitting...")
            break

cap.release()
cv2.destroyAllWindows()