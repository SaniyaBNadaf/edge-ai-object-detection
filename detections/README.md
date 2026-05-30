# Edge AI Based Real-Time Object Detection System

## Overview

This project demonstrates real-time object detection using YOLOv8 and OpenCV.

The system captures live video from a webcam and detects objects in real time. It displays bounding boxes, counts detected persons, calculates FPS, saves detection images, and stores detection logs in CSV format.

## Features

- Real-time object detection
- YOLOv8 Nano model
- Person counting
- FPS monitoring
- Automatic image capture
- CSV detection logging
- Edge AI deployment ready

## Technologies Used

- Python
- OpenCV
- YOLOv8
- Ultralytics
- Computer Vision

## Project Workflow

Camera → OpenCV → YOLOv8 → Detection → Logging → Display

## Future Improvements

- Raspberry Pi deployment
- Jetson Nano optimization
- TensorRT acceleration
- Custom object training

## Run

```bash
pip install -r requirements.txt
python main.py
```

## Author

SANIYA B NADAF