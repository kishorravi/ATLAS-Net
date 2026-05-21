# ATLAS-Net: Attention-Augmented Lightweight Transformer Architecture for Colorectal Histopathological Tissue Classification

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

Official implementation of **ATLAS-Net**, a hybrid deep learning framework integrating **ResNet50V2**, **CBAM attention**, and a **lightweight Transformer encoder** for multiclass colorectal histopathological tissue classification.

This repository accompanies the research paper:

> **ATLAS-Net: Attention-Augmented Lightweight Transformer Architecture for Colorectal Histopathological Tissue Classification**

---

## Overview

ATLAS-Net is a hybrid deep learning framework designed for **computational pathology** and **histopathological tissue classification**. The model combines:

- **ResNet50V2 backbone** for robust local feature extraction
- **CBAM (Convolutional Block Attention Module)** for spatial and channel attention refinement
- **Lightweight Transformer encoder** for long-range contextual dependency modeling

The framework is evaluated on:

- **NCT-CRC-HE-100K** (training/validation dataset)
- **CRC-VAL-HE-7K** (independent external testing dataset)

### Key Features

✅ Hybrid CNN + Attention + Transformer architecture  
✅ Lightweight and computationally efficient design  
✅ External validation on unseen histopathology dataset  
✅ Stratified cross-validation evaluation  
✅ Reproducible training pipeline

---

## Architecture

The proposed architecture consists of the following stages:

1. **Input preprocessing**
   - Image resizing: `224 × 224 × 3`
   - Pixel normalization: `[-1,1]`

2. **Feature extraction**
   - `ResNet50V2` backbone with ImageNet pretrained weights

3. **Attention refinement**
   - `CBAM`
   - Channel attention
   - Spatial attention

4. **Contextual modeling**
   - Lightweight Transformer Encoder
   - Multi-head self-attention (`4 heads`)
   - Key dimension = `64`
   - Feed-forward hidden dimension = `256`

5. **Classification head**
   - Dense layers with dropout regularization
   - Softmax output for multiclass prediction

---

## Dataset

### 1. NCT-CRC-HE-100K
Training and validation dataset for colorectal histopathology classification.

### 2. CRC-VAL-HE-7K
Independent external validation dataset.

Dataset source:

- **Zenodo**: https://zenodo.org/record/1214456

Please download the datasets and organize them as follows:

```text
dataset/
│── NCT-CRC-HE-100K/
│   ├── ADI/
│   ├── BACK/
│   ├── DEB/
│   ├── LYM/
│   ├── MUC/
│   ├── MUS/
│   ├── NORM/
│   ├── STR/
│   └── TUM/
│
│── CRC-VAL-HE-7K/
    ├── ADI/
    ├── BACK/
    ├── DEB/
    ├── LYM/
    ├── MUC/
    ├── MUS/
    ├── NORM/
    ├── STR/
    └── TUM/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/ATLAS-Net.git
cd ATLAS-Net
```

Create environment:

```bash
conda create -n atlasnet python=3.10
conda activate atlasnet
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Requirements

Main dependencies:

```text
tensorflow>=2.x
keras
numpy
opencv-python
matplotlib
scikit-learn
seaborn
pandas
tqdm
```

Install manually:

```bash
pip install tensorflow keras numpy opencv-python matplotlib scikit-learn seaborn pandas tqdm
```

---

## Training

Run model training:

```bash
python train.py
```

### Training Configuration

| Parameter | Value |
|------------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Batch Size | 32 |
| Epochs | 50 |
| Input Size | 224×224×3 |
| Random Seed | 123 |
| Loss Function | Categorical Crossentropy |

### Data Augmentation

The following augmentations are applied:

- Rotation = `20°`
- Zoom = `0.2`
- Horizontal Flip
- Vertical Flip
- Shear = `0.2`

---

## Evaluation

Run evaluation:

```bash
python evaluate.py
```

Evaluation metrics:

- Accuracy
- Precision
- Recall
- Weighted F1-score
- ROC-AUC
- Confusion Matrix

---

## Results

ATLAS-Net demonstrates strong classification performance on colorectal histopathological tissue classification tasks.

### Performance Metrics

| Metric | Score |
|--------|--------|
| Accuracy | XX.XX% |
| Precision | XX.XX% |
| Recall | XX.XX% |
| F1-score | XX.XX% |
| AUC | XX.XX |

*(Update with your final results.)*

---

## Reproducibility

To ensure reproducibility:

- Fixed random seed = `123`
- Stratified cross-validation
- Standardized preprocessing
- Public implementation

---

## Citation

If you use this work, please cite:

```bibtex
@article{atlasnet2025,
  title={ATLAS-Net: Attention-Augmented Lightweight Transformer Architecture for Colorectal Histopathological Tissue Classification},
  author={Your Name},
  journal={Journal Name},
  year={2025}
}
```

---

## License

This project is released under the **MIT License**.

---

## Contact

For questions or collaborations:

**Your Name**  
Email: your.email@domain.com
