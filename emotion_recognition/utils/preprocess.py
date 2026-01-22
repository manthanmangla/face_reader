"""
Image preprocessing utilities for emotion recognition.
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_train_transform():
    """Get training transforms with data augmentation."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_val_transform():
    """Get validation transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def preprocess_face_for_inference(face_image: np.ndarray) -> torch.Tensor:
    """
    Preprocess a face image (numpy array) for inference.
    
    Args:
        face_image: Face image as numpy array (BGR format from OpenCV)
    
    Returns:
        Preprocessed tensor ready for model input
    """
    # Convert BGR to RGB
    face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(face_rgb)
    
    # Apply validation transforms
    transform = get_val_transform()
    tensor = transform(pil_image)
    
    # Add batch dimension
    tensor = tensor.unsqueeze(0)
    
    return tensor
