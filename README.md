# DeepFake-Mitigation-through-ART-AVDF

---

# 🎭 Audio-Visual Deepfake Detection System

This repository contains an end-to-end **Audio-Visual Deepfake Detection** pipeline built using deep learning techniques. The system jointly analyzes **speech (audio)** and **lip movement (video)** to detect whether a video is  **real or fake** , leveraging both modalities for improved robustness.

The project is implemented entirely in **PyTorch** and is designed to run on  **Google Colab with GPU support** .

---

## 📌 Project Overview

Deepfake videos often manipulate either facial expressions or voice, but relying on a single modality can lead to false predictions. This project solves that by:

* Extracting **audio embeddings** from speech
* Extracting **visual embeddings** from lip movement regions
* **Fusing both representations** to make a final deepfake prediction

---

## 🧠 Key Features

* 🎧 **Audio Feature Extraction** using pretrained **Wav2Vec 2.0**
* 👄 **Visual Feature Extraction** from lip ROI using **MediaPipe + CNN**
* 🔀 **Multimodal Fusion Model** (Audio + Video)
* 📊 **Evaluation using ROC-AUC and ROC Curve**
* 🗂️ Proper **train / validation / test splits**
* ⚡ Optimized for **GPU acceleration**

---

## 🗃️ Dataset Used

* **FakeAVCeleb v1.2**
  * Contains real and fake celebrity videos
  * Includes both **audio** and **video** deepfake manipulations

> Dataset is expected in `.zip` format and extracted inside Google Colab or local storage.

---

## 🏗️ Project Pipeline

```
FakeAVCeleb Dataset
        │
        ├── Audio Extraction → Wav2Vec 2.0 → Audio Embeddings
        │
        ├── Video Frames → Lip ROI (MediaPipe) → Visual Embeddings
        │
        └── Feature Fusion → Classifier → Real / Fake Prediction
```

---

## 🧪 Model Architecture

### 🔊 Audio Branch

* Pretrained **Wav2Vec 2.0**
* Outputs frame-level audio embeddings

### 🎥 Visual Branch

* Lip region extracted using **MediaPipe Face Mesh**
* CNN-based feature extractor on lip ROIs

### 🔀 Fusion

* Temporal pooling on both modalities
* Feature concatenation
* Fully connected layers for classification

---

## 📊 Evaluation Metrics

* **ROC-AUC Score**
* **ROC Curve**
* Binary Classification Accuracy

---

## 🛠️ Technologies & Libraries

* Python
* PyTorch
* Hugging Face Transformers
* MediaPipe
* OpenCV
* Scikit-learn
* PIL
* NumPy

---

## 🚀 How to Run

### 1️⃣ Open in Google Colab

Upload the notebook and enable GPU:

```
Runtime → Change runtime type → GPU
```

### 2️⃣ Install Dependencies

All required libraries are installed inside the notebook.

### 3️⃣ Set Dataset Path

Update the dataset path:

```python
ZIP_PATH = "/content/drive/MyDrive/Datasets/FakeAVCeleb_v1.2.zip"
```

### 4️⃣ Run All Cells

The notebook handles:

* Data extraction
* Feature generation
* Training
* Evaluation

---

## 📁 Directory Structure

```
art_avdf_full/
│
├── data/
│   ├── audio/
│   └── video/
│
├── splits/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
├── models/
├── results/
└── logs/
```

---

## ⚠️ Notes

* Designed primarily for **research and academic use**
* Training time depends heavily on GPU availability
* Lip extraction may fail for low-quality or occluded videos

---

## 📌 Future Improvements

* Attention-based multimodal fusion
* Real-time inference pipeline
* Transformer-based visual encoder
* Cross-dataset generalization testing
