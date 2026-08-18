import threading
import time
import serial

PORT = "COM5"
BAUDRATE = 115200  # 可依需求調整為 9600 等

try:
    ser = serial.Serial(PORT, BAUDRATE, timeout=0.5)
    print(f"成功開啟 {PORT}，鮑率：{BAUDRATE}")
except Exception as e:
    print(f"無法開啟串口 {PORT}: {e}")
    exit(1)

# 背景接收執行緒
running = True


def receive_thread():
    while running:
        if ser.in_waiting > 0:
            data = ser.read(ser.in_waiting)
            try:
                text = data.decode("utf-8")
                print(f"\n[收到回傳] {text}\n> ", end="")
            except UnicodeDecodeError:
                print(f"\n[收到 HEX] {data.hex()}\n> ", end="")
        time.sleep(0.05)


rx = threading.Thread(target=receive_thread, daemon=True)
rx.start()

print("請輸入要發送的文字（輸入 'exit' 離開）：")
try:
    while True:
        msg = input("> ")
        if msg.lower() == "exit":
            break
        if msg:
            ser.write((msg + "\n").encode("utf-8"))
            print(f"[已發送] {msg}")
finally:
    running = False
    ser.close()
    print("串口已關閉。")