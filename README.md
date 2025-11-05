# 🚗 Lane Detection using OpenCV

This project implements a **real-time lane detection system** using Python, OpenCV, and NumPy.  
It processes video frames to detect left and right lane lines, smooths their positions over time, and displays a guidance overlay with driving lane offset.

---

## 🧠 Features
- Detects lane lines from road video footage
- Calculates and visualizes lane center vs. vehicle center offset
- Uses Canny edge detection + Hough Transform
- Smooths lane detection over time with a moving average
- Real-time video processing with OpenCV

---

## 🗂️ Project Structure
LaneDetection/
│
├── lane_detection.py # main Python script
├── requirements.txt # dependencies
└── README.md # project documentation

## ⚙️ Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR-USERNAME/LaneDetection.git
   cd LaneDetection

2. Install the dependencies:
   pip install -r requirements.txt
▶️ Usage

1. Place your road video (e.g., test.mp4) anywhere on your system.
2. Run the script:
   python lane_detection.py
3.When prompted, enter your video path, for example:
  Enter your video path: C:/Users/You/Videos/test.mp4
4.Press Q to exit the window.

🎥 Output
The program displays:
Detected lane lines (green)
Center line (blue)
Vehicle center (red)
Offset value in pixels (white text)

🧩 Dependencies

Python 3.7+
OpenCV
NumPy
