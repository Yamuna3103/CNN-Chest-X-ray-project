# 🩺 MedAI - Pneumonia Detection using CNN

## 📌 Overview
MedAI is a deep learning-based web application that detects **Pneumonia from Chest X-ray images** using a Convolutional Neural Network (CNN).  
The app allows users to upload an X-ray image and get **real-time predictions with confidence scores**.

---

## 🚀 Features
- Upload chest X-ray images (JPG/PNG)
- Real-time prediction using trained CNN model
- Displays result: **Normal / Pneumonia**
- Shows confidence score for prediction
- Downloadable medical report
- User-friendly interface built with Streamlit

---

## 🧠 Model Details
- Model Type: Convolutional Neural Network (CNN)
- Framework: TensorFlow / Keras
- Input Size: 150 x 150 pixels
- Output: Binary Classification (Normal vs Pneumonia)

---

## 🛠️ Tech Stack
- Python
- TensorFlow, Keras
- NumPy
- PIL (Image Processing)
- Streamlit (Deployment)

---

## ⚙️ How It Works
1. User uploads a chest X-ray image
2. Image is resized and normalized
3. Preprocessed image is passed to CNN model
4. Model predicts the class (Normal / Pneumonia)
5. Confidence score is displayed

---

## 📂 Project Structure
