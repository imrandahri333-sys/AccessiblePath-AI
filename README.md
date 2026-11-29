# AccessiblePath AI

AI-powered four-class road/path condition classification.

## Classes
- blocked_path
- broken_path
- clear_path
- waterlogged_path

## Model
MobileNetV2 with ImageNet pretrained weights.
Input: 224x224 RGB
Output: 4 classes

## Dataset
Total images: 2000
Training: 1400
Validation: 300
Testing: 300

## Evaluation
Training accuracy: 93.64%
Validation accuracy: 87.67%
Test accuracy: 92.67%

## Run
Install dependencies:
pip install -r requirements.txt

Start application:
python app.py

Note: Model predictions are experimental and require real-world validation.
