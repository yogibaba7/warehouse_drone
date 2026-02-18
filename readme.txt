

# Intelligent Object Recognition and Query System for Warehouse Robotics

This repository contains a prototype system for a warehouse robot that can:

1. Detect and locate objects using OpenCV  
2. Classify detected objects using a trained ML model  
3. Answer handling-related questions using a Retrieval-Augmented Generation (RAG) pipeline  
4. (Optional) Integrate all 3 modules into one end-to-end demo  

---

## 📌 Project Structure

drone_ai/
│
├── part1_cv/
│   ├── detects_objects.py
│   ├── sample_inputs/
│   ├── sample_outputs/
│
├── part2_ml/
│   ├── training.py
│   ├── inference.py
│   ├── dataset/
│   │   ├── train/
│   │   └── val/
│   ├── saved_models/
│   └── results/
│
├── part3_rag/
│   ├── rag_pipeline.py
│   ├── demo_queries.py
│   ├── docs/
│   └── results/
│
├── part4_integration/
│   ├── integration_pipeline.py
│   └── results/
│
├── requirements.txt
└── README.md
---

## ⚙️ Setup Instructions

### Create Virtual Environment (Recommended)

```bash
python -m venv drone_ai
````

Activate:

**Windows**

```bash
drone_ai\Scripts\activate
```

**Linux/Mac**

```bash
source drone_ai/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dependencies (requirements.txt)

Main libraries used:

* OpenCV
* NumPy
* Torch + TorchVision
* scikit-learn
* matplotlib
* Pillow
* sentence-transformers (for embeddings in RAG)

---

## ✅ Part 1: Computer Vision Module (OpenCV)

### 🎯 Goal

Detect warehouse objects (boxes/packages/pallets) using:

* Edge detection + contour analysis

### ▶️ Run on Image

```bash
python part1_cv/detects_objects.py --image part1_cv/sample_inputs/warehousebox1.jpg --out part1_cv/sample_outputs/result.jpg
```

### ▶️ Run on Video

```bash
python part1_cv/detects_objects.py --video part1_cv/sample_inputs/test_video.mp4 --out part1_cv/sample_outputs/output.mp4
```


## ✅ Part 2: Machine Learning Model (Transfer Learning)

### 🎯 Goal

Train a classifier into 3 categories:

* fragile
* heavy
* hazardous

### 📂 Dataset Format Required

```
part2_ml/dataset/
  train/
    fragile/
    heavy/
    hazardous/
  val/
    fragile/
    heavy/
    hazardous/
```

### ▶️ Train Model


python part2_ml/training.py

### ▶️ Inference on New Image


python part2_ml/inference.py


Outputs:

* prediction in terminal
* output image saved in `part2_ml/results/`

### 📊 Metrics Produced

* Accuracy
* Precision / Recall
* Confusion Matrix image
* Performance report text file

---

## ✅ Part 3: RAG System (Robotics Documentation QA)

### 🎯 Goal

Answer natural language questions using a small document knowledge base.

Documents stored in:


part3_rag/docs/


### ▶️ Run Demo Queries


python part3_rag/demo_queries.py


Output saved in:

part3_rag/results/rag_demo_answers.txt

---

## ✅ Part 4: Integration (OpenCV + ML + RAG)

### 🎯 Goal

End-to-end pipeline:

1. Detect object using OpenCV
2. Crop detected region
3. Classify it using ML model
4. Ask RAG system: how to handle it

### ▶️ Run Integration Demo


python part4_integration/integration_pipeline.py


Outputs saved in:


part4_integration/results/

---

## 📁 Results Folder Content

Each module has its own results folder containing:

* Sample input/output images
* Saved model weights
* Confusion matrix
* Performance report
* RAG answers file
* Screenshots of working pipeline

---

## ⚠️ Challenges Faced + Solutions

### 1) OpenCV contour detection was noisy

**Problem:** Many false detections due to background edges
**Solution:** Used sharpening + Canny + dilation + contour filtering (min area, width/height thresholds)

### 2) Training took too long on CPU

**Problem:** ResNet was heavy and slow
**Solution:** Used MobileNetV2 (lightweight) and reduced input size (128x128)

### 3) Wrong class predictions during inference

**Problem:** Label mismatch possible due to folder ordering
**Solution:** Used ImageFolder class order and ensured CLASS_NAMES matches the dataset folder structure


## 📌 Notes / Limitations

* OpenCV detection is not as accurate as YOLO or deep learning detectors.
* ML model accuracy depends on dataset quality.
* RAG uses small synthetic docs, so answers are limited to available text.

---

