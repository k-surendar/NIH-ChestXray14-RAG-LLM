
# NIH ChestXray14: Multi-label Thoracic Disease Classification with CNNs + RAG-Grounded LLM

## Project Overview

This project builds an assistive AI system for chest X-ray analysis using the NIH ChestXray14 dataset.

### Features

- Multi-label classification (14 diseases)
- Custom CNN
- ResNet18 Transfer Learning
- VGG19 Transfer Learning
- Grad-CAM Explainability
- Retrieval-Augmented Generation (RAG)
- Gemini 2.5 Flash LLM
- FAISS Vector Search

## Model Results

| Model | Mean AUROC |
|--------|------------|
| Custom CNN | 0.6723 |
| ResNet18 | 0.7067 |
| VGG19 | 0.6567 |

ResNet18 achieved the best performance and was selected as the final model.

## Technologies

- Python
- PyTorch
- Torchvision
- Grad-CAM
- FAISS
- Sentence Transformers
- Google Gemini API

## Disclaimer

This project is intended for educational purposes only and should not be used as a medical diagnostic system.
