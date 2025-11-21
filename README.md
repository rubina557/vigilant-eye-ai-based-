# Vigilant Eye

**Stay Awake, Stay Safe** - An AI-powered drowsiness detection system designed to monitor driver fatigue in real-time using computer vision and machine learning.

## Overview

Vigilant Eye is a desktop application that uses facial landmark detection to analyze eye closure (EAR - Eye Aspect Ratio), mouth openness (MAR - Mouth Aspect Ratio), and head pose to detect signs of drowsiness. The system provides real-time alerts through visual indicators and audio alarms to prevent accidents caused by fatigue.

## Features

- **Real-Time Video Processing**: Captures and analyzes camera feed at 15 FPS for stable performance
- **Multi-Modal Detection**:
  - Eye closure detection using EAR threshold
  - Mouth yawning detection using MAR
  - Head pose estimation (head down, looking away, head tilt)
  - Comprehensive fatigue scoring algorithm
- **Medical-Grade Thresholds**:
  - Microsleep: ≥3.0 seconds eye closure
  - Drowsiness: ≥5.0 seconds eye closure
  - Emergency: ≥10.0 seconds eye closure
  - Head Tilt Alert: ≥3.0 seconds with closed eyes
  - Fatigue Threshold: 60% fatigue score
- **Interactive GUI**:
  - Live camera feed with facial overlays
  - Real-time metrics display (EAR, MAR, Fatigue %, Head Status)
  - Alert status indicators with color-coded warnings
  - Fatigue trend chart visualization
  - Customizable audio alerts with volume control
- **Safety Features**:
  - Thread-safe processing to prevent GUI freezing
  - Automatic alarm activation/deactivation based on alert levels
  - Session logging and statistics tracking
  - Overlay toggle for privacy

## Installation

### Prerequisites
- Python 3.7+
- Webcam/camera device

### Dependencies
Install the required packages using pip:

```bash
pip install -r requirements.txt
pip install customtkinter pygame
```

Required packages:
- opencv-python
- mediapipe
- numpy
- scipy
- pandas
- imutils
- matplotlib
- tk (usually included with Python)
- customtkinter
- pygame (for audio)
- PIL (Pillow, usually included)

### Audio Assets
Place alarm sound files (.wav format) in the `assets/` directory. The application will automatically scan and allow selection of available alarms.

## Usage

1. **Launch the Application**:
   ```bash
   python src/gui.py
   ```

2. **Start Monitoring**:
   - Click "Start Monitoring" to begin camera capture and analysis
   - Ensure good lighting and position your face clearly in the camera view
   - The system will display real-time metrics and alert status

3. **Configure Settings**:
   - Select preferred alarm sound from the dropdown
   - Adjust alarm volume using the slider
   - Toggle facial overlays on/off for privacy

4. **Monitor Alerts**:
   - **Green (ALL CLEAR)**: Normal operation
   - **Orange (MICROSLEEP)**: Brief eye closure detected
   - **Red (DROWSINESS)**: Extended eye closure
   - **Dark Red (EMERGENCY)**: Critical drowsiness level
   - **Purple (HEAD TILT)**: Head tilt with closed eyes

5. **Stop Monitoring**:
   - Click "Stop Monitoring" to end the session
   - View fatigue trend chart for session analysis

## Architecture

### Core Components
- **GUI (gui.py)**: Main CustomTkinter interface handling user interaction and display
- **Detector (detector.py)**: Computer vision processing using MediaPipe for facial landmarks
- **Metrics (metrics.py)**: Fatigue calculation and statistical tracking
- **Utils (utils.py)**: Helper functions and utilities

### Threading Model
- **Camera Thread**: Dedicated capture loop for video input
- **Processing Thread**: AI analysis and GUI updates
- **Main Thread**: Tkinter event loop for responsive UI

## Safety Notice

⚠️ **This is not a medical device.** Vigilant Eye is designed as a safety assistant and should not replace professional medical advice or replace proper rest. Always prioritize safety and take breaks when feeling fatigued.


