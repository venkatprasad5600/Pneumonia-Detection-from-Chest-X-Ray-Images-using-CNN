# Pneumonia-Detection-from-Chest-X-Ray-Images-using-CNN

# Problem Statement

Pneumonia is a life-threatening respiratory condition that requires early diagnosis.
This project builds a deep learning model to classify chest X-ray images as:

1) PNEUMONIA
2) NORMAL
Using transfer learning with ResNet50, the goal is to assist automated medical screening systems.

# Dataset

Dataset: Labeled Chest X-Ray Images
Source: Kaggle (tolgadincer/labeled-chest-xray-images)
Classes: NORMAL, PNEUMONIA
Image Size: Resized to 224 × 224

Data split:
Train
Test

# Model Architecture

Base Model:

1) ResNet50 (ImageNet pretrained)
2) Top layers removed
3) Backbone frozen

Custom Head:

1) GlobalAveragePooling2D
2) Dense(512, ReLU)
3) Dropout(0.5)
4) Dense(1, Sigmoid)

Loss: Binary Crossentropy
Optimizer: Adam (lr = 1e-4)
Epochs: 10

# Data Augmentation

To improve generalization:

1) Rotation (20°)
2) Zoom (15%)
3) Width/Height shift
4) Horizontal flip
5) Rescaling (1/255)

# Results

Example Predictions:
PNEUMONIA → Confidence: 0.91
NORMAL → Confidence: 0.52

# Observations

1) Transfer learning significantly reduces training time.
2) Model performs well on clear pneumonia cases.
3) Borderline cases show lower confidence.
4) Possible class imbalance impact.
