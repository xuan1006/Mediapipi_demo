import cv2
import numpy as np
import time

def run_fluro_check_pass_fail():
    # 1. 開啟攝影機 ( Index 1 + CAP_DSHOW 喚醒羅技鏡頭)
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    
    # 設定解析度 (1280x720)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("錯誤：無法開啟攝影機 Index 1！請確認裝置連線。")
        return

    # 建立動態背景扣除器 (DBS) - MOG2 算法
    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)

    print("=== 洗手清潔度精密分析系統 (Pass/Fail 模式)启动 ===")
    print("重要提示：請先讓攝影機對準【空箱子】1-2 秒，讓它學習背景。")
    print("然後再將手伸入。按下 'q' 鍵離開。")

    # 預留學習時間
    time.sleep(1)

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 鏡頭畫面左右翻轉 (像鏡子一樣直覺)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # -------------------------------------------------------------
        # A. DBS 第一階段：精確框出手部區域 (ROI)
        # 扣除背景所有單純光線與固定紫光
        # -------------------------------------------------------------
        blurred_frame = cv2.GaussianBlur(frame, (5, 5), 0)
        
        # 應用背景扣除器，得到「手部總 Mask」
        hand_roi_mask = backSub.apply(blurred_frame)
        
        # 形態學修補手部 Mask (MORPH_CLOSE 連通區域，MORPH_OPEN 去除小噪點)
        kernel_roi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        hand_roi_mask = cv2.morphologyEx(hand_roi_mask, cv2.MORPH_CLOSE, kernel_roi)
        hand_roi_mask = cv2.morphologyEx(hand_roi_mask, cv2.MORPH_OPEN, kernel_roi)
        
        # 計算手部像素總面積 (DBS 抓到的新移動物體面積)
        hand_pixel_count = cv2.countNonZero(hand_roi_mask)

        # -------------------------------------------------------------
        # B. 第二階段：精密螢光反光抓取 (限定在手 Mask 內)
        # 保持原本的精密判定：多色彩空間融合判定 (HSV) + 精細形態學
        # 螢光劑 = 爆亮 + 偏青藍/灰白 + 飽和度偏低 (濾除深紫皮膚)
        # -------------------------------------------------------------
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_chan, s_chan, v_chan = cv2.split(hsv)

        # 條件 A：增加抓取：爆亮特徵偵測
        FLUOR_V_THRESH_SENSITIVE = 160 
        _, mask_fluor_v = cv2.threshold(v_chan, FLUOR_V_THRESH_SENSITIVE, 255, cv2.THRESH_BINARY)
        
        # 條件 B：減低誤判：利用飽和度濾除深紫皮膚 (S值過高代表鮮豔紫色)
        FLUOR_S_MAX_THRESH = 120 
        _, mask_non_skin_color = cv2.threshold(s_chan, FLUOR_S_MAX_THRESH, 255, cv2.THRESH_BINARY_INV)
        
        # 條件 C：色彩特徵偵測 (捕捉黃綠到青藍色範圍，濾除偏紅皮膚)
        lower_fluo_color = np.array([35, 10, 140]) # 放寬飽和度(10)，捕捉更多樣螢光
        upper_fluo_color = np.array([125, 255, 255])
        mask_fluo_color_range = cv2.inRange(hsv, lower_fluo_color, upper_fluo_color)

        # 【核心融合】：爆亮 AND 色彩符合 AND 非鮮豔深紫
        combined_fluor_mask_raw = cv2.bitwise_and(mask_fluor_v, mask_fluo_color_range)
        combined_fluor_mask_raw = cv2.bitwise_and(combined_fluor_mask_raw, combined_fluor_mask_raw, mask=mask_non_skin_color)

        # 限定螢光遮罩在手部總範圍內
        final_fluor_mask = cv2.bitwise_and(combined_fluor_mask_raw, combined_fluor_mask_raw, mask=hand_roi_mask)
        
        # 精細形態學去噪 (MORPH_OPEN 去除單點)
        kernel_noise_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final_fluor_mask = cv2.morphologyEx(final_fluor_mask, cv2.MORPH_OPEN, kernel_noise_sm)

        # 計算手部螢光劑像素點數
        fluo_pixel_count = cv2.countNonZero(final_fluor_mask)

        # -------------------------------------------------------------
        # C. 視覺化標註：將符合精密判定的區域用亮紅色標註
        # -------------------------------------------------------------
        display_frame = frame.copy()
        
        # 將螢光殘留處塗成透明亮紅色標註
        mask_indices = np.where(final_fluor_mask > 0)
        overlay_frame = frame.copy()
        alpha = 0.6 # 透明度 60%
        overlay_frame[mask_indices[0], mask_indices[1], :] = \
            (1-alpha) * overlay_frame[mask_indices[0], mask_indices[1], :] + \
            alpha * np.array([0, 0, 255], dtype=np.uint8)
        display_frame = overlay_frame

        # -------------------------------------------------------------
        # D. 【關鍵修改】嚴格 PASS/FAIL 判定與顯示
        # -------------------------------------------------------------
        # 解析度 1280x720 的最低手部判定門檻 (約 3.5% 面積)
        MIN_HAND_AREA = 1280 * 720 * 0.035 

        # 繪製資訊背景欄 (縮小背景欄以符合 Pass/Fail 顯示)
        cv2.rectangle(display_frame, (10, 10), (250, 60), (0, 0, 0), -1)

        if hand_pixel_count > MIN_HAND_AREA: # 有手伸入
            # 計算殘留面積比 (絕對不會大於 100%)
            residue_ratio = (fluo_pixel_count / hand_pixel_count) * 100

            # --------------------------------------------------
            # 【關鍵修改】精密判定邏輯：只要超過 1% 就 FAIL
            # --------------------------------------------------
            if residue_ratio <= 0.001: # 1% 以下乾淨
                status_color = (0, 255, 0)    # 綠色
                status_text = "STATUS: PASS"
            else: # 超過 1% 骯髒
                status_color = (0, 0, 255)    # 紅色
                status_text = "STATUS: FAIL"

            cv2.putText(display_frame, status_text, (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 3, cv2.LINE_AA)
        
        else: # 沒有手或面積太小，視為「空箱」，自動隱藏所有判定
            cv2.putText(display_frame, "READY: No Hand...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

        # -------------------------------------------------------------
        # E. 【關鍵修改】只顯示一個精密標註畫面，不輸出 Mask
        # -------------------------------------------------------------
        # 將 frame 也進行 CLAHE 對比強化方便觀察，但不影響演算法
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab_disp = cv2.cvtColor(display_frame, cv2.COLOR_BGR2LAB)
        lab_disp[:,:,0] = clahe.apply(lab_disp[:,:,0])
        enhanced_display_frame = cv2.cvtColor(lab_disp, cv2.COLOR_LAB2BGR)

        # 縮放顯示以便符合螢幕大小 (70% 顯示)
        h, w = enhanced_display_frame.shape[:2]
        scale_percent = 70 
        resized_view = cv2.resize(enhanced_display_frame, (int(w * scale_percent / 100), int(h * scale_percent / 100)))

        cv2.imshow("Hand Wash Pass/Fail INSPECTION", resized_view)

        # 按下 'q' 鍵離開程式
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_fluro_check_pass_fail()