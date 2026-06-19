# Door status detection and logging

## Overview

Door status detection and logging is a real-time computer vision application designed to monitor a door using CCTV footage and automatically determine whether the door is in an **OPEN** or **CLOSED** state.

The system uses machine learning techniques to analyze the visual appearance of the door and maintain activity logs throughout the monitoring period. It records:

* First Opened Time
* Last Closed Time
* Current Door Status
* Real-Time Status Updates

The application supports multiple video sources including live CCTV streams, USB webcams, and recorded video files.

---


## System Architecture

```text
Video Source
      │
      ▼
Frame Acquisition
      │
      ▼
ROI Selection
      │
      ▼
HOG Feature Extraction
      │
      ▼
SVM Classification
      │
      ▼
Open / Closed Prediction
      │
      ▼
Timestamp Logging
      │
      ▼
Live Monitoring Dashboard
```

---

## Project Workflow

### 1. ROI Selection

The user selects the door region manually during startup using OpenCV's ROI selection tool.

```python
ROI_BOX = cv2.selectROI(
    "Window_Frame",
    initial_frame,
    fromCenter=False,
    showCrosshair=True
)
```

For fixed CCTV installations, coordinates may also be hardcoded:

```python
ROI_BOX = [800, 500, 120, 200]
```

---

### 2. Feature Extraction

The selected door region is converted into HOG descriptors.

HOG (Histogram of Oriented Gradients) captures:

* Edge information
* Shape structure
* Texture patterns

These features help distinguish between open and closed door appearances.

---

### 3. Machine Learning Classification

A Linear Support Vector Machine (SVM) is trained using labeled examples.

Output Classes:

| Prediction | Meaning     |
| ---------- | ----------- |
| 0          | Door Closed |
| 1          | Door Open   |

The trained model predicts the state of the door for every incoming frame.

---

### 4. Timestamp Logging

The system continuously evaluates door status.

#### First Open Logic

When the door is detected as OPEN for the first time:

```text
First Open Time = Current Timestamp
```

#### Last Close Logic

Whenever the door is detected as CLOSED:

```text
Last Close Time = Current Timestamp
```

This ensures that:

* The first opening event is preserved.
* The latest closing event is always maintained.

---

## Technologies Used

### Programming Language

* Python 3.13

### Libraries

* OpenCV (cv2)
* NumPy
* Datetime
* OS

### Machine Learning Components

* HOG (Histogram of Oriented Gradients)
* Linear SVM (Support Vector Machine)

### Development Tools

* Visual Studio Code
* GitHub
* CCTV Camera / RTSP Streams

---

## Installation

Install all required dependencies:

```bash
pip install opencv-python
pip install numpy
```

or

```bash
pip install -r requirements.txt
```

---



## Dataset Collection

The model is trained using manually collected images from the target environment.

### Data Collection Procedure

1. Launch dataset collection script.
2. Draw ROI around the door.
3. Capture images in different lighting conditions.
4. Capture images at different opening angles.

### Keyboard Controls

| Key | Action                  |
| --- | ----------------------- |
| c   | Save Closed Door Sample |
| o   | Save Open Door Sample   |
| q   | Quit                    |

### Dataset Used

| Class  | Images |
| ------ | ------ |
| Open   | 150    |
| Closed | 150    |

Total Samples: **300 Images**

Additional images may be added to improve robustness.

---

## Repository Structure

```text
Door_Status_Detection_Logging/
│
├── dataset/
│   ├── open/
│   └── closed/
│
├── models/
│   └── door_svm_model.xml
│
├── train/
│   └── train_svm.py
│
├── src/
│   └── live_tracker.py
│
├── requirements.txt
│
└── README.md
```

---

## Training the Model

Run:

```bash
python train/train_svm.py
```

The script:

* Loads training images
* Extracts HOG features
* Trains Linear SVM
* Calculates training accuracy
* Saves trained model

Output:

```text
Dataset Loaded Successfully
Extracting HOG Features...
Training SVM...
Training Accuracy: 97.8%
Model Saved Successfully
```

---

## Running Live Monitoring

Run:

```bash
python src/live_tracker.py
```

Supported Sources:

### RTSP CCTV

```python
source = "rtsp://username:password@ip:port/stream"
```

### USB Webcam

```python
source = 0
```

### Local Video

```python
source = "door_video.avi"
```

---

## Sample Output

```text
Connecting to live stream...

[SUCCESS] Live feed connection established!

Target acquired!
Coordinates locked in: [820, 400, 325, 630]

System Monitoring Started.
Press 'q' inside the video window to quit.

[2026-06-19 09:15:32]
Door Status : OPEN
First Open Time : 2026-06-19 09:15:32
Last Close Time : None

[2026-06-19 09:18:04]
Door Status : CLOSED
First Open Time : 2026-06-19 09:15:32
Last Close Time : 2026-06-19 09:18:04
```

---

## Visual Interface

The application provides a live monitoring window displaying:

* Door ROI Boundary
* Current Door Status
* First Open Time
* Last Close Time

### Color Indicators

🟢 Green Box → Door Open

🔴 Red Box → Door Closed

---

## Applications

* Office Entry Monitoring
* Restricted Area Surveillance
* Laboratory Access Monitoring
* Security Audit Logging

---

Door status detection and logging combines computer vision, machine learning, and real-time video analytics to deliver an accurate, lightweight, and scalable door monitoring solution capable of operating across various surveillance environments.
