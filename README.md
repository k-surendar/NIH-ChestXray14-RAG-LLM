# 🩺 NIH ChestXray14: Multi-label Thoracic Disease Classification with CNNs + RAG-Grounded LLM

> **An end-to-end Healthcare AI system for multi-label chest X-ray disease classification using Deep Learning, Grad-CAM Explainability, Retrieval-Augmented Generation (RAG), and Gemini LLM.**

---

## 📌 Project Overview

Chest X-ray interpretation is one of the most common diagnostic tasks in radiology. Manual analysis is time-consuming and subject to variability, especially in high-volume healthcare environments.

This project presents an **AI-assisted chest X-ray interpretation system** that combines **Computer Vision** and **Generative AI** to:

* Detect multiple thoracic diseases from chest X-rays.
* Explain model predictions using **Grad-CAM**.
* Retrieve clinically relevant disease information using **RAG (Retrieval-Augmented Generation)**.
* Generate structured, grounded, and non-diagnostic summaries using **Google Gemini 2.5 Flash**.

> **Note:** This system is designed as an assistive AI tool and **must not be used as a substitute for professional medical diagnosis.**

---

# 🎯 Business Use Cases

* Assist radiologists by prioritizing abnormal chest X-rays.
* Provide AI-assisted clinical decision support.
* Improve transparency through visual explanations (Grad-CAM).
* Generate consistent, citation-backed interpretation reports.
* Support workflow analytics and quality assurance.

---

# 📊 Dataset

**Dataset:** NIH ChestXray14

* 112,120 frontal chest X-ray images
* 14 thoracic disease labels
* Multi-label classification problem
* Publicly available through Kaggle

### Disease Labels

* Atelectasis
* Cardiomegaly
* Effusion
* Infiltration
* Mass
* Nodule
* Pneumonia
* Pneumothorax
* Consolidation
* Edema
* Emphysema
* Fibrosis
* Pleural Thickening
* Hernia

---

# 🚀 Project Pipeline

```text
Chest X-ray Image
        │
        ▼
Data Preprocessing
        │
        ▼
Patient-wise Train / Validation / Test Split
        │
        ▼
CNN Models
(Custom CNN | ResNet18 | VGG19)
        │
        ▼
Multi-label Disease Prediction
        │
        ▼
Grad-CAM Explainability
        │
        ▼
Knowledge Base Retrieval (FAISS)
        │
        ▼
Gemini 2.5 Flash LLM
        │
        ▼
Grounded Medical Interpretation
        │
        ▼
Non-Diagnostic Disclaimer
```

---

# 🧠 Models Implemented

## 1. Custom CNN

A CNN built from scratch using PyTorch.

* Convolution Layers
* Max Pooling
* ReLU Activation
* Fully Connected Layers
* Sigmoid Output (14 labels)

---

## 2. ResNet18 (Transfer Learning)

* Pretrained on ImageNet
* Final layer modified for 14 outputs
* Best performing model

---

## 3. VGG19 (Transfer Learning)

* Pretrained on ImageNet
* Fine-tuned classifier
* Performance comparison with ResNet18

---

# 📈 Model Performance

| Model      | Epochs |   Mean AUROC |
| ---------- | -----: | -----------: |
| Custom CNN |      3 |   **0.6723** |
| ResNet18   |      5 | **0.7067** ✅ |
| VGG19      |      3 |   **0.6567** |

### Best Model

**ResNet18** achieved the highest Mean AUROC and was selected for the final deployment pipeline.

---

# 🔥 Grad-CAM Explainability

Grad-CAM was integrated to visualize the regions of the chest X-ray that contributed most strongly to model predictions.

Features:

* Original Chest X-ray
* Heatmap Generation
* Overlay Visualization
* Model Interpretability

This improves transparency and helps users understand model attention.

---

# 🤖 Retrieval-Augmented Generation (RAG)

A lightweight medical knowledge base was created containing descriptions of all 14 thoracic diseases.

Pipeline:

* Knowledge Base
* Text Chunking
* SentenceTransformer Embeddings
* FAISS Vector Database
* Semantic Retrieval

Retrieved medical notes are supplied to the LLM to ensure grounded responses.

---

# 💬 LLM Interpretation Layer

Google Gemini 2.5 Flash is used to generate structured reports containing:

* Predicted Findings
* Clinical Context
* Interpretation
* Confidence Discussion
* References
* Non-Diagnostic Disclaimer

Example Output:

```text
Predicted Findings

• Infiltration (0.3242)
• Effusion (0.2746)

Clinical Context

Infiltration refers to abnormal material within the lung parenchyma.

Effusion refers to fluid accumulation within the pleural cavity.

Interpretation

The model indicates mild evidence suggestive of these findings.
Confidence remains relatively low and should be interpreted cautiously.

Disclaimer

This AI-generated report is intended for educational and assistive
purposes only and is not a medical diagnosis.
```

---

# 📂 Repository Structure

```
NIH-ChestXray14-RAG-LLM/
│
├── dataset.py
├── transforms.py
├── customcnn.py
├── disease_notes.txt
├── requirements.txt
├── README.md
├── NIH_ChestXray14_Project.ipynb
│
├── outputs/
│   ├── GradCAM Images
│   └── LLM Reports
│
└── models/
    ├── Custom CNN
    ├── ResNet18
    └── VGG19
```

---

# 🛠️ Technologies Used

### Programming

* Python

### Deep Learning

* PyTorch
* Torchvision

### Computer Vision

* CNN
* ResNet18
* VGG19
* Grad-CAM

### Data Processing

* Pandas
* NumPy
* Pillow

### Evaluation

* AUROC
* Precision
* Recall
* F1 Score

### Generative AI

* Google Gemini 2.5 Flash
* Prompt Engineering

### RAG

* Sentence Transformers
* FAISS

### Development

* Google Colab
* GitHub

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/NIH-ChestXray14-RAG-LLM.git
```

Move into the project folder

```bash
cd NIH-ChestXray14-RAG-LLM
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ How to Run

1. Download the NIH ChestXray14 dataset.
2. Update dataset paths inside the notebook.
3. Run preprocessing.
4. Train Custom CNN.
5. Train ResNet18.
6. Train VGG19.
7. Generate Grad-CAM visualizations.
8. Build the FAISS index.
9. Configure your Gemini API key.
10. Generate AI-assisted interpretation reports.

---

# 📌 Key Features

* Multi-label disease classification
* Transfer Learning
* Explainable AI
* Grad-CAM visualization
* Retrieval-Augmented Generation
* Gemini-powered interpretation
* Citation-aware summaries
* Safety-focused disclaimer
* Modular PyTorch implementation

---

# 📚 Future Improvements

* DenseNet121 implementation
* Vision Transformer (ViT)
* MLflow experiment tracking
* FastAPI deployment
* Streamlit web application
* Docker containerization
* Cloud deployment (AWS/GCP/Azure)

---

# ⚠️ Disclaimer

This project is intended **only for educational, research, and demonstration purposes**.

The generated predictions and AI summaries **must not** be interpreted as medical diagnoses or used for clinical decision-making. Any findings should always be reviewed by a qualified healthcare professional.

---

# 👨‍💻 Author

**Surendar K**

Healthcare AI | Machine Learning | Deep Learning | Computer Vision | Generative AI

If you found this project useful, consider giving it a ⭐ on GitHub!
