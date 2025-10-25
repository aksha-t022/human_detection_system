# Human Detection Using YOLOv4

A Python-based human detection system using YOLOv4 deep learning model with GUI interface.

## Features
- Detects and counts people in images
- Real-time object tracking (CentroidTracker)
- User-friendly Tkinter GUI
- Confidence score display
- Bounding box visualization

## Prerequisites
- Python 3.7 - 3.11
- pip package manager

## Installation

1. **Clone the repository:**
git clone https://github.com/aksha-t022/human-detection.git
cd human-detection
2. **Install required libraries:**
pip install opencv-python numpy scipy pillow

3. **Download YOLOv4 weights:**
https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights


Or download manually from: [YOLOv4 Weights](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights)

Place the `yolov4.weights` file in the project root directory.

## Usage

Run the application:

1. GUI window opens
2. Click "Select Image" button
3. Choose an image with people
4. View detection results with bounding boxes and count

python main_detection.py


## Project Structure
human-detection/
├── centroidtracker.py # Object tracking algorithm
├── main_detection.py # Main GUI application
├── yolov4.cfg # YOLOv4 configuration
├── coco.names # COCO dataset class names
├── yolov4.weights # Model weights (download separately)
├── .gitignore # Git ignore file
└── README.md # This file

## Technologies Used
- **YOLOv4** - Object detection model
- **OpenCV** - Computer vision library
- **NumPy** - Numerical computing
- **SciPy** - Distance calculations
- **Tkinter** - GUI framework
- **Pillow** - Image processing

## Applications
- People counting in retail/events
- Crowd monitoring
- Social distancing enforcement
- Security surveillance
- Occupancy tracking

## License
MIT License

## Author
Akshat
