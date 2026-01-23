# Facial Expression Recognition System

A real-time facial expression recognition system using MobileNetV2 and MTCNN for 7-class emotion classification.

## ⚠️ Important Disclaimer

**This system detects facial expressions, NOT mood or mental state.**

This is a computer vision system that classifies facial expressions into predefined categories (angry, disgust, fear, happy, sad, surprise, neutral). It does NOT:
- Infer psychological mood or mental health status
- Detect identity or recognize individuals
- Provide medical or psychological diagnoses
- Make assumptions about a person's emotional state beyond visible facial expressions

The system analyzes facial muscle movements and patterns to classify expressions, which may not always reflect internal emotional states.

## Features

- **7-class emotion classification**: angry, disgust, fear, happy, sad, surprise, neutral
- **Real-time webcam inference** with temporal smoothing
- **MTCNN face detection** (PyTorch-only via facenet-pytorch) for robust face localization
- **MobileNetV2 backbone** (pretrained on ImageNet) for efficient CPU inference
- **FER2013-style dataset structure** support
- **No TensorFlow dependency** - pure PyTorch implementation

## Project Structure

```
emotion_recognition/
├── data/
│   ├── train/          # Training images organized by class
│   └── val/            # Validation images organized by class
├── models/
│   ├── mobilenet_emotion.py
│   └── emotion_model.pth  # Saved model (after training)
├── train.py
├── inference_webcam.py
├── utils/
│   ├── face_detector.py
│   ├── preprocess.py
│   └── labels.py
├── requirements.txt
└── README.md
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Organize your dataset in FER2013-style folder structure:

```
data/
├── train/
│   ├── angry/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
└── val/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── sad/
    ├── surprise/
    └── neutral/
```

**Requirements:**
- JPG or PNG images only
- Faces must be visible
- One dominant face per image
- Minimum: 100 images per class in `train/` (less will train, but poorly)
- Minimum: 10 images per class in `val/`

**Validate your dataset:**
```bash
python utils/validate_dataset.py
```

For detailed dataset preparation instructions, see [DATASET_PREPARATION.md](DATASET_PREPARATION.md).

## Training

Train the model with default settings:

```bash
python train.py
```

### Training Options

```bash
python train.py \
    --data_dir data \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.001 \
    --freeze_backbone \
    --model_dir models
```

**Arguments:**
- `--data_dir`: Path to data directory (default: `data`)
- `--batch_size`: Batch size for training (default: 32)
- `--epochs`: Number of training epochs (default: 50)
- `--lr`: Learning rate (default: 0.001)
- `--freeze_backbone`: Freeze MobileNetV2 backbone weights (recommended initially)
- `--model_dir`: Directory to save models (default: `models`)

The best model (based on validation accuracy) will be saved as `models/emotion_model.pth`.

### Training Details

- **Input size**: 224×224 pixels
- **Data augmentation**: Random horizontal flip, rotation, color jitter
- **Normalization**: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Loss function**: CrossEntropyLoss
- **Optimizer**: Adam
- **Device**: Automatically uses GPU if available, otherwise CPU

## Webcam Inference

Run real-time emotion recognition from webcam:

```bash
python inference_webcam.py
```

### Inference Options

```bash
python inference_webcam.py \
    --model_path models/emotion_model.pth \
    --camera 0 \
    --smoothing 5
```

**Arguments:**
- `--model_path`: Path to trained model (default: `models/emotion_model.pth`)
- `--camera`: Camera index (default: 0)
- `--smoothing`: Number of predictions to average for temporal smoothing (default: 5)

**Controls:**
- Press `q` to quit

The system will:
1. Detect faces in each frame using MTCNN
2. Extract and preprocess face regions
3. Predict emotion using the trained model
4. Apply temporal smoothing to reduce flickering
5. Display bounding box and emotion label on the frame

## Model Architecture

- **Backbone**: MobileNetV2 (pretrained on ImageNet)
- **Classifier**: Custom 2-layer MLP with dropout
  - Input: 1280 features (MobileNetV2 output)
  - Hidden: 128 units with ReLU
  - Output: 7 classes (emotions)
- **Total parameters**: ~3.5M (efficient for CPU inference)

## Technical Details

### Face Detection
- **Method**: MTCNN (Multi-task Cascaded Convolutional Networks) from facenet-pytorch
- **Implementation**: Pure PyTorch - no TensorFlow required
- **Features**: Multi-scale detection, facial keypoint localization
- **Output**: Bounding boxes with confidence scores
- **Device**: Automatically uses GPU if available, otherwise CPU

### Image Preprocessing
- Resize to 224×224
- BGR to RGB conversion
- Normalize using ImageNet statistics
- Tensor conversion with batch dimension

### Temporal Smoothing
- Maintains a sliding window of recent predictions
- Uses mode (most frequent) of recent predictions
- Reduces label flickering in video streams

## Performance

- **CPU inference**: ~15-30 FPS (depending on hardware)
- **GPU inference**: ~60+ FPS
- **Face detection**: ~10-20ms per frame
- **Model inference**: ~5-10ms per face

## Troubleshooting

### Model file not found
If you see "Model file not found", make sure you've trained the model first:
```bash
python train.py
```

### Camera not opening

**Common causes and solutions:**

1. **Camera permissions (macOS/Linux)**
   - macOS: System Settings > Privacy & Security > Camera
   - Grant permission to Terminal or your Python IDE
   - Restart terminal/IDE after granting permissions

2. **Test camera availability:**
   ```bash
   python utils/test_camera.py --list
   ```

3. **Try different camera indices:**
   ```bash
   python inference_webcam.py --camera 1
   python inference_webcam.py --camera 2
   ```

4. **Check if another app is using the camera**
   - Close other apps that might use the camera (Zoom, FaceTime, etc.)

5. **macOS specific:**
   - If using Terminal, you may need to grant permissions explicitly
   - Try running from a different terminal or IDE

### Low accuracy
- Ensure dataset has sufficient samples per class (recommended: 1000+ per class)
- Check data quality and labeling
- Try unfreezing backbone for fine-tuning
- Adjust learning rate and training epochs

### MTCNN installation issues
If facenet-pytorch installation fails, try:
```bash
pip install facenet-pytorch --upgrade
```

**Note**: This project uses the PyTorch-only MTCNN implementation from facenet-pytorch. TensorFlow is NOT required and should not be installed.

## License

This project is provided as-is for educational and research purposes.

## Citation

If you use this code, please cite:
- MobileNetV2: [Sandler et al., 2018](https://arxiv.org/abs/1801.04381)
- MTCNN: [Zhang et al., 2016](https://arxiv.org/abs/1604.02878)
