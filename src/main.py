import cv2
import numpy as np
import datetime
import os

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
CCTV_SOURCE = r''
IMG_WIDTH, IMG_HEIGHT = 64, 128

def model():
    # Load the trained AI model
    if not os.path.exists("door_classification/models/door_svm_model.xml"):
        print("Error: 'door_svm_model.xml' missing. Run your training script first!")
        exit()
    svm = cv2.ml.SVM_load("door_classification/models/door_svm_model.xml")
    hog = cv2.HOGDescriptor(_winSize=(IMG_WIDTH, IMG_HEIGHT), _blockSize=(16, 16), _blockStride=(8, 8), _cellSize=(16, 16), _nbins=9)
    return svm,hog

def Draw_box():
    cap = cv2.VideoCapture(CCTV_SOURCE, cv2.CAP_FFMPEG)
    initial_frame=None
    for i in range(2):
        ret, initial_frame = cap.read()
        if not ret or initial_frame is None:
            print("Could not grab the initial setup frame.")
            exit()
    Window_Frame="Drag Box Around the Door and Press ENTER"      # Draw the tracking area with your mouse
    cv2.namedWindow(Window_Frame, cv2.WINDOW_NORMAL)
    ROI_BOX = cv2.selectROI(Window_Frame, initial_frame, fromCenter=False,showCrosshair=True)
    cap.release()
    cv2.destroyAllWindows()
    return ROI_BOX
   

def run(ROI_BOX,svm,hog):
    cv2.namedWindow("Live Door Monitoring System", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Live Door Monitoring System", 1024, 768)
    cap = cv2.VideoCapture(CCTV_SOURCE, cv2.CAP_FFMPEG)
    first_opened_time = None   # Variables for tracking timestamps
    last_closed_time = None
    current_state = None  
    print("Live tracker started. Monitoring the door...")
    while cap.isOpened():
        if not cap.grab(): 
            continue
        ret, frame = cap.retrieve()
        if not ret or frame is None: 
            continue
        x, y, w, h = ROI_BOX
        cropped_door = frame[y:y+h, x:x+w]

        # Process the crop for the AI model
        gray_door = cv2.cvtColor(cropped_door, cv2.COLOR_BGR2GRAY)
        image_variance = np.var(gray_door)
        # A broken grey network frame has a variance near 0.
        if image_variance < 10.0:
            continue
        resized_door = cv2.resize(gray_door, (IMG_WIDTH, IMG_HEIGHT))
        hog_features = hog.compute(resized_door).flatten()
        hog_features = np.array([hog_features], dtype=np.float32)
        # Ask the AI model to predict: 0 = Closed, 1 = Open
        _,response = svm.predict(hog_features)
        predicted_label = int(response)
        
        # Check for state changes and update timestamps
        if predicted_label != current_state:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            if predicted_label == 1: # Just opened
                if first_opened_time is None:
                    first_opened_time = now
            else: # Just closed
                last_closed_time = now
                
            current_state = predicted_label
            print(f"[{now}] Door changed state. First Open: {first_opened_time} | Last Close: {last_closed_time}")

        # Visual overlays on the video screen
        status_str = "OPEN" if current_state == 1 else "CLOSED"
        color = (0, 255, 0) if current_state == 1 else (0, 0, 255)
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"Status: {status_str}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"First Opened: {first_opened_time}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Last Closed: {last_closed_time}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Live Door Monitoring System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def main():
    ROI_BOX=Draw_box()
    svm,hog=model()
    model()
   # Draw_box()
    run(ROI_BOX,svm,hog)

if __name__ == "__main__":
    main()
