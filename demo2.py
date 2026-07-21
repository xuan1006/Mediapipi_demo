import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0) #開啟攝像機

while True:
    ret, frame = cap.read() #讀取攝像機畫面
    if not ret:
        print("無法讀取攝像機畫面")
        break

    cv2.imshow("Joyous img", frame) #顯示攝像機畫面

    if cv2.waitKey(1) == ord("q"): #按下 q 鍵退出
        print("Quitting...")
        break
