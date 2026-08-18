import cv2
import time
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions                                  #指定模型檔案的路徑
HandLandmarker = mp.tasks.vision.HandLandmarker                     #偵測器的核心執行類別
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions       #手部偵測器的詳細參數設定類別
RunningMode = mp.tasks.vision.RunningMode                           #設定偵測模式（支援單張圖片 IMAGE、影片串流 VIDEO、或鏡頭即時串流 LIVE_STREAM）

# 把這個檔案換成你下載好的 hand_landmarker.task
model_path = "C:\\Users\\user\\Documents\\Mediapipi_demo\\hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),          #告訴偵測器模型檔案放在哪裡
    running_mode=RunningMode.VIDEO,                                 #設定運行模式為 VIDEO，代表我們會一格一格依序輸入影片畫面
    num_hands=1,                                                    #限制畫面中最多只偵測 1 隻手（若要偵測雙手可改為 2）
    min_hand_detection_confidence=0.5,                              #手部偵測的最低信心度門檻（0.5 代表有 50% 把握是手才進行定位)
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

        #將 BGR 轉換成 RGB，因為 mediapipe 的模型是使用 RGB 色彩空間
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)         
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # 當畫面中有手時，終端機（Terminal）會印出密密麻麻的 21 個手部關節座標（x, y, z）
        print(result.hand_landmarks)

        cv2.imshow("Joyous img", frame)
        
        #案q離開
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quitting...")
            break

cap.release()
cv2.destroyAllWindows()