# Underwater Acoustic Classification using Deep Learning

An end-to-end underwater bioacoustic classification pipeline using Machine Learning and Deep Learning.

---

## Project Overview

This project implements a complete underwater acoustic classification pipeline capable of automatically classifying marine mammal vocalizations from underwater audio recordings.

The system downloads the dataset automatically, preprocesses underwater recordings into fixed-length clips, converts them into Mel spectrograms, trains multiple machine learning and deep learning models, and predicts species from unseen audio recordings.

---

## Motivation

Passive Acoustic Monitoring (PAM) is widely used for

- Marine biodiversity monitoring
- Underwater surveillance
- Marine mammal conservation
- Oceanographic research
- Underwater communication systems

This project explores how Deep Learning can automatically classify underwater acoustic signals while following good machine learning practices such as group-based evaluation to prevent data leakage.

---

# Dataset

**Dataset**

Watkins Marine Mammal Sound Database

The project automatically downloads the dataset using the Hugging Face Datasets API.

Species used:

- Sperm Whale
- Humpback Whale
- Short-Finned Pacific Pilot Whale
- Fin Whale
- Fraser's Dolphin
- Bowhead Whale
- Long-Finned Pilot Whale
- Bearded Seal

---

# Project Pipeline

```mermaid
flowchart TD

A["Watkins Marine Mammal Dataset (.wav recordings)"]
B["Automatic Dataset Download"]
C["Audio Preprocessing"]
D["3-second Audio Segmentation"]
E["Mel Spectrogram Generation"]
F["Data Augmentation"]
G["Group-based Train/Test Split"]
H["MFCC Feature Extraction"]
I["Random Forest"]
J["CNN"]
K["Weighted CNN"]
L["ResNet18 Transfer Learning"]
M["Model Evaluation"]
N["Prediction on New WAV Files"]

A --> B
B --> C
C --> D
D --> E
E --> F
F --> G

G --> H
H --> I

G --> J
G --> K
G --> L

I --> M
J --> M
K --> M
L --> M

M --> N
```

---

# Project Structure

```
UnderwaterML/

├── data/
│   ├── raw/
│   └── processed/
│
├── images/
│   ├── model_comparison.png
│   ├── confusion_matrix_weighted_cnn.png
│   └── pipeline.png
│
├── models/
│
├── results/
│
├── src/
│
├── README.md
│
└── requirements.txt
```

---

# Data Processing

The preprocessing pipeline performs:

- Automatic dataset download
- Audio normalization
- 3-second clip generation
- Mel Spectrogram generation
- Feature extraction (MFCC baseline)
- Data augmentation
- Group-based train/test split

---

# Models Implemented

## 1. Random Forest

Features

- MFCC
- Chroma
- Spectral Centroid
- Spectral Bandwidth
- Zero Crossing Rate

Accuracy

**82.60%**

---

## 2. Convolutional Neural Network (CNN)

Input

Mel Spectrogram

Accuracy

**86.51%**

---

## 3. Weighted CNN

Improvements

- Class-balanced loss
- Data augmentation
- Group-based evaluation

Best Accuracy

**93.72%**

---

## 4. ResNet18 (Transfer Learning)

Transfer Learning using pretrained ImageNet weights.

Best Accuracy

**93.59%**

---

# Model Comparison

<p align="center">
<img src="images/model_comparison.png" width="700">
</p>

---

# Confusion Matrix

<p align="center">
<img src="images/confusion_matrix_weighted_cnn.png" width="850">
</p>

---

# Results

| Model | Accuracy |
|--------|----------|
| Random Forest | 82.60% |
| CNN | 86.51% |
| **Weighted CNN** | **93.72%** |
| ResNet18 | 93.59% |

---

# Prediction Pipeline

The project supports inference on unseen audio recordings.

```
Input WAV

↓

Audio Segmentation

↓

Mel Spectrogram

↓

Weighted CNN

↓

Species Prediction
```

Example:

```
Input:
train_57.wav

↓

Prediction

Sperm Whale
Confidence: 88.17%
```

---

# Technologies Used

- Python
- PyTorch
- TorchVision
- Librosa
- NumPy
- Matplotlib
- Scikit-learn
- Hugging Face Datasets

---

# Key Learning Outcomes

Through this project I learned:

- Audio signal preprocessing
- Digital Signal Processing (DSP)
- MFCC feature extraction
- Mel Spectrogram generation
- CNN architecture design
- Transfer Learning
- Group-based train/test splitting
- Data augmentation
- Model evaluation
- Confusion matrix analysis
- Deep Learning for underwater acoustics

---

# Future Work

- Real-time underwater acoustic monitoring
- Streaming audio inference
- Unknown species detection
- Acoustic anomaly detection
- Edge deployment
- Underwater vessel detection
- Integration with underwater sensing platforms

---

# Installation

Clone the repository

```bash
git clone https://github.com/Aresol999/Underwater-Acoustic-Classification.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Download the dataset

```bash
python download_dataset.py
```

Generate clips

```bash
python src/make_clips.py
```

Generate spectrograms

```bash
python src/make_spectrograms.py
```

Train the Weighted CNN

```bash
python src/train_cnn_weighted.py
```

Run prediction

```bash
python src/predict_wav.py path/to/audio.wav
```

---

# Notes

The project uses **group-based train/test splitting** based on the original audio recording to avoid data leakage between training and testing. This provides a more realistic estimate of model performance than a random clip-level split.

---

# Author

**Arnav Kadyan**

B.Tech Computer Science & Engineering  
Vellore Institute of Technology

Internship Project – AiKairos Pvt. Ltd.
