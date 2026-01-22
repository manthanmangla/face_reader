"""
Face detection using MTCNN from facenet-pytorch.
"""

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

class FaceDetector:
    """MTCNN-based face detector for emotion recognition using facenet-pytorch."""
    
    def __init__(self):
        """
        Initialize MTCNN face detector.
        """
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.detector = MTCNN(
            keep_all=True,
            device=device
        )
    
    def detect_faces(self, image: np.ndarray):
        """
        Detect faces in an image.
        
        Args:
            image: Input image as numpy array (BGR format from OpenCV)
        
        Returns:
            List of detected faces, each containing:
            - 'box': [x, y, width, height]
            - 'confidence': Detection confidence
        """
        # Convert BGR to RGB (facenet_pytorch expects RGB)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces using facenet_pytorch MTCNN
        # Returns: (boxes, probs) where boxes and probs can be None if no faces detected
        boxes, probs = self.detector.detect(rgb_image)
        
        faces = []
        
        # Handle case when no faces are detected
        if boxes is None or probs is None or len(boxes) == 0:
            return faces
        
        # Ensure boxes and probs have the same length
        if len(boxes) != len(probs):
            return faces
        
        # Convert boxes to list of face dictionaries
        for i, (box, prob) in enumerate(zip(boxes, probs)):
            # Convert prob to float if it's a numpy/tensor type
            prob_value = float(prob.item()) if hasattr(prob, 'item') else float(prob)
            
            # Skip low confidence detections
            if prob_value < 0.5:
                continue
            
            # Box format from facenet_pytorch: [x1, y1, x2, y2]
            # Convert to Python native types if numpy arrays
            x1, y1, x2, y2 = box
            if hasattr(x1, 'item'):
                x1, y1, x2, y2 = float(x1.item()), float(y1.item()), float(x2.item()), float(y2.item())
            else:
                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
            
            # Ensure coordinates are valid and within image bounds
            h, w = image.shape[:2]
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(w, int(x2))
            y2 = min(h, int(y2))
            
            # Skip invalid boxes
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Convert to [x, y, width, height] format
            width = x2 - x1
            height = y2 - y1
            
            face_dict = {
                'box': [x1, y1, width, height],
                'confidence': prob_value
            }
            
            faces.append(face_dict)
        
        return faces
    
    def extract_face(self, image: np.ndarray, face_box: dict, margin: float = 0.2):
        """
        Extract and crop face region from image.
        
        Args:
            image: Input image as numpy array (BGR format)
            face_box: Face detection result containing 'box' key
            margin: Margin to add around face (as fraction of box size)
        
        Returns:
            Cropped face image as numpy array, or None if extraction fails
        """
        x, y, width, height = face_box['box']
        
        # Ensure coordinates are valid
        h, w = image.shape[:2]
        x = max(0, int(x))
        y = max(0, int(y))
        width = max(1, int(width))
        height = max(1, int(height))
        
        # Add margin
        margin_x = int(width * margin)
        margin_y = int(height * margin)
        
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(w, x + width + margin_x)
        y2 = min(h, y + height + margin_y)
        
        # Skip invalid regions
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Extract face region
        face_crop = image[y1:y2, x1:x2]
        
        if face_crop.size == 0:
            return None
        
        return face_crop
