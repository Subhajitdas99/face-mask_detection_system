# 😷 Face Mask Detection System (Real-Time)

A real-time face mask detection system built using **Deep Learning**, **TensorFlow**, and **OpenCV**, enhanced with **voice alerts** when a person is detected without a mask.

---

## 🔍 Features
- Real-time face detection using OpenCV DNN
- Face mask classification using MobileNetV2
- Voice alert every 3 seconds when "No Mask" is detected
- Efficient memory usage using ImageDataGenerator
- Runs smoothly on CPU (GPU optional)

---

## 🧠 Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- MobileNetV2
- NumPy
- playsound (audio alerts)

---

## 📁 Project Structure
face-mask-detection/
├── detect_mask_video.py
├── train_mask_detector.py
├── model/
├── face_detector/
├── assets/
├── dataset/
├── requirements.txt
└── README.md