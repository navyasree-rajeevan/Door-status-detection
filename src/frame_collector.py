import cv2
import os
import numpy as np
os.makedirs("dataset/open", exist_ok=True)
os.makedirs("dataset/closed", exist_ok=True)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

CCTV_SOURCE = ''

def Drawing_ROI():
    cap = cv2.VideoCapture(CCTV_SOURCE, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("Success:opening CCTV stream")
        exit()
    for i in range(3):
        initial_frame=None
        ret, initial_frame = cap.read()
        if not ret or initial_frame is None:
            print("Could not grab the initial setup frame.")
            exit()
    Window_Frame="Drag Box Around the Door and Press ENTER"      # Draw the tracking area with your mouse
    cv2.namedWindow(Window_Frame, cv2.WINDOW_NORMAL)
    ROI_BOX = cv2.selectROI(Window_Frame, initial_frame, fromCenter=False,showCrosshair=True)
    cv2.destroyWindow(Window_Frame)
    return ROI_BOX,cap

def Create_Open_Close(ROI_BOX,cap):
    print("Press 'c' to save closed doors | Press 'o' to save open doors | Press 'q' to quit")
    closed_count = len(os.listdir("dataset/closed"))
    open_count = len(os.listdir("dataset/open"))
    while cap.isOpened():
        # IMPORTANT: Grab and retrieve separate loop to fix POC stream errors
        if not cap.grab():
            continue
        ret, frame = cap.retrieve() 
        if not ret or frame is None:
            continue
        x, y, w, h = ROI_BOX
        cropped_door = frame[y:y+h, x:x+w]
        gray_door = cv2.cvtColor(cropped_door, cv2.COLOR_BGR2GRAY)

        image_variance = np.var(gray_door)
            # A standard image has a texture variance above 100. 
            # A broken grey network frame has a variance near 0.
        if image_variance < 10.0:
            # Ignore this frame completely and jump to the next one
            continue
        
        # Draw a green target box on the main stream display screen
        display_frame = frame.copy()
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow("Live cctv Feed", display_frame)
        if cropped_door.size > 0:
            cv2.imshow("Cropped Door Preview", cropped_door)
            
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c'):
            closed_count += 1
            cv2.imwrite(f"dataset/closed/closed_{closed_count}.jpg", cropped_door)
            print(f"Saved Closed Frame #{closed_count}", end="\r")
            
        elif key == ord('o'):
            open_count += 1
            # FIXED: Changed typo comma to a proper folder slash
            cv2.imwrite(f"dataset/open/open_{open_count}.jpg", cropped_door)
            print(f"Saved Open Frame #{open_count}", end="\r")
            
        elif key == ord('q'): #to quit
            break
    cap.release()
    cv2.destroyAllWindows()

def main():
    ROI_BOX,cap=Drawing_ROI()
    Drawing_ROI()
    Create_Open_Close(ROI_BOX,cap)

if __name__=="__main__":
    main()
