# 🩺 NIH Chest X-ray Disease Classification with Explainable AI & Streamlit

> An end-to-end AI-powered healthcare application that detects multiple thoracic diseases from chest X-ray images using Deep Learning, provides visual explanations through Grad-CAM, and generates AI-assisted clinical interpretations using Retrieval-Augmented Generation (RAG).

---

## 📌 Project Overview

This project focuses on the automatic detection of **14 thoracic diseases** from chest X-ray images using a deep learning model based on **ResNet18**. To improve model transparency, **Grad-CAM** is used to highlight the image regions responsible for predictions. The application also integrates a **Retrieval-Augmented Generation (RAG)** layer to generate informative clinical interpretations.

A user-friendly **Streamlit web application** allows users to upload X-ray images and instantly receive disease predictions, confidence scores, Grad-CAM visualizations, and AI-generated explanations.

---

## 🎯 Objectives

- Detect multiple thoracic diseases from chest X-ray images.
- Improve diagnostic transparency using Explainable AI (Grad-CAM).
- Generate AI-assisted medical interpretations using RAG.
- Provide an interactive web interface for real-time predictions.

---

## 🏥 Diseases Detected

- Atelectasis
- Cardiomegaly
- Effusion
- Infiltration
- Mass
- Nodule
- Pneumonia
- Pneumothorax
- Consolidation
- Edema
- Emphysema
- Fibrosis
- Pleural Thickening
- Hernia

---

## 🚀 Features

- ✅ Multi-label Chest X-ray Classification
- ✅ Transfer Learning with ResNet18
- ✅ Explainable AI using Grad-CAM
- ✅ Retrieval-Augmented Generation (RAG)
- ✅ Fast Prediction
- ✅ Interactive Streamlit Dashboard
- ✅ Upload Your Own Chest X-ray
- ✅ Confidence Scores for Each Disease
- ✅ AI-generated Clinical Interpretation

---

## 🛠️ Tech Stack

### Programming Language

- Python

### Deep Learning

- PyTorch
- Torchvision
- ResNet18

### Explainable AI

- Grad-CAM

### Web Application

- Streamlit

### Backend

- FastAPI

### AI Interpretation

- Retrieval-Augmented Generation (RAG)

### Data Processing

- Pandas
- NumPy
- Pillow
- OpenCV

### Visualization

- Matplotlib

---

## 📂 Project Structure

```
Chest-Xray-Disease-Classification/
│
├── app.py                      # Streamlit Application
├── predict.py                  # Prediction Script
├── model.py                    # ResNet18 Model
├── gradcam.py                  # Grad-CAM Implementation
├── rag.py                      # RAG Interpretation
├── disease_notes.txt           # Medical Knowledge Base
├── models/
│   └── resnet18_best.pth
│
├── dataset/
│
├── outputs/
│   ├── predictions/
│   └── gradcam/
│
├── notebooks/
│
├── requirements.txt
│
└── README.md
```

---

## 📊 Model Performance

| Metric | Value |
|---------|--------|
| Mean AUROC | **0.71** |
| Model | ResNet18 |
| Learning Type | Multi-label Classification |
| Transfer Learning | Yes |

---

## 🖥️ Streamlit Dashboard

The Streamlit application enables users to:

- Upload Chest X-ray Images
- Predict Multiple Diseases
- Display Confidence Scores
- Visualize Grad-CAM Heatmaps
- Generate AI-based Clinical Interpretation
- Provide a Clean and Interactive User Interface

---

## 📷 Application Preview

### Home Page

<img width="1835" height="857" alt="image" src="https://github.com/user-attachments/assets/651ea396-509d-4efd-9585-6d2155dc4b44" />


### Prediction Result

(Add Screenshot)

### Grad-CAM Visualization

<img width="1821" height="850" alt="image" src="https://github.com/user-attachments/assets/9f2aeb75-7bae-4831-ad93-d71213719027" />


### AI-generated Interpretation

<img width="1806" height="880" alt="image" src="https://github.com/user-attachments/assets/89668100-9e71-4534-9dbe-f00ff873876f" />


---

## 📦 Installation

Clone the repository

```bash
git clone https://github.com/k-surendar/[(https://github.com/k-surendar/NIH-ChestXray14-RAG-LLM.git)]
```

Move into project folder



Install dependencies

```bash
pip install -r requirements.txt
```

Run Streamlit

```bash
streamlit run NIH_app.py
```

---

## 📈 Workflow

1. Upload Chest X-ray
2. Image Preprocessing
3. Disease Prediction using ResNet18
4. Generate Confidence Scores
5. Produce Grad-CAM Visualization
6. Retrieve Relevant Medical Knowledge
7. Generate AI Interpretation
8. Display Results on Streamlit Dashboard

---

## 💡 Future Improvements

- Deploy on Streamlit Community Cloud
- Docker Containerization
- User Authentication
- PDF Report Generation
- Integration with PACS/Hospital Systems
- Support DICOM Images
- Mobile-Friendly Interface

---

## 👨‍💻 Author

**K. Surendar**

AI & Machine Learning Engineer

📧 Email: ksurendar2017@gmail.com

🔗 LinkedIn:
https://www.linkedin.com/in/surendar-k-a88078369

💻 GitHub:
https://github.com/k-surendar

---

## ⭐ If you found this project useful, don't forget to Star the repository!



