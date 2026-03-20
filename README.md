# Real-Time-Visual-Detection: Fire Detection System

This is a real-time Fire Detection System built using Python, OpenCV, and YOLOv8. It was developed as an Electrothon project. The system not only detects fires but also continuously monitors their growth rate to classify the threat level effectively, displaying intuitive on-screen alerts and a custom UI.

## Features

- **YOLOv8 Object Detection**: Uses a custom-trained YOLOv8 model (`fire_model.pt`) to accurately identify fire in real-time.
- **Dynamic Threat Assessment**: Analyzes the growth rate of the detected fire area across frames to evaluate the threat level:
  - 🔴 **HIGH THREAT**: >6% growth per frame (Evacuate)
  - 🟠 **MEDIUM THREAT**: >3% growth per frame (Alert)
  - 🟡 **LOW THREAT**: >1% growth per frame (Monitor)
  - 🟢 **MONITORING**: Stable fire presence
- **Custom UI Overlay**: 
  - Top alert bar indicating the current threat status.
  - Side analysis panel tracking detection counts, fire area percentage, and real-time growth rate.
  - Interactive bottom player bar displaying playback progress, FPS, and confidence levels.
- **Interactive Controls**:
  - `Space`: Pause / Play
  - `R`: Reset the video to the beginning
  - `Q`: Quit the application
- **Logging (Optional)**: Capable of logging event alerts to `fire_log.txt` and triggering an audible beep (can be uncommented in the code).

## Prerequisites

Before running the application, make sure you have installed the required dependencies:

```bash
pip install opencv-python numpy ultralytics
```

## Setup & Usage

1. Clone or download this repository.
2. Ensure you have the custom YOLO model `fire_model.pt` in the same directory.
3. Place a sample video (e.g., `fire_video2.mp4`) in the directory, or change the `cv2.VideoCapture()` source to your webcam (`0`).
4. Run the fire detection script:

```bash
python fire_detectB.py
```

## Project Structure

- `fire_detectB.py` - The main Python script running the detection logic and rendering the UI.
- `fire_model.pt` - The trained YOLOv8 weights file for fire detection.
- `fire_log.txt` - Output log file for recorded fire threats (currently disabled by default).
- `yolov8n.pt` - Base YOLOv8 Nano model (can be used for general object detection if integrated).
- `backup.py` - Additional backup or secondary detection script.

## Acknowledgements

- Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- UI and image processing via [OpenCV](https://opencv.org/).