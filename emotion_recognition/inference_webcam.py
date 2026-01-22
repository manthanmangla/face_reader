"""
Real-time emotion recognition from webcam using MTCNN and MobileNetV2.
"""

import torch
import cv2
import numpy as np
import argparse
import os
import sys
from collections import deque

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.mobilenet_emotion import EmotionNet
from utils.face_detector import FaceDetector
from utils.preprocess import preprocess_face_for_inference
from utils.labels import NUM_CLASSES, get_emotion_name

class EmotionPredictor:
    """Emotion predictor with temporal smoothing."""
    
    def __init__(self, model_path, device, smoothing_window=5):
        """
        Initialize emotion predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            device: PyTorch device
            smoothing_window: Number of predictions to average for smoothing
        """
        self.device = device
        self.smoothing_window = smoothing_window
        self.prediction_history = deque(maxlen=smoothing_window)
        
        # Load model
        self.model = EmotionNet(num_classes=NUM_CLASSES, freeze_backbone=True)
        checkpoint = torch.load(model_path, map_location=device)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Try loading directly (if saved as state_dict only)
            self.model.load_state_dict(checkpoint)
        
        self.model = self.model.to(device)
        self.model.eval()
        
        print(f'Model loaded from {model_path}')
    
    def predict(self, face_image):
        """
        Predict emotion from face image.
        
        Args:
            face_image: Face image as numpy array (BGR format)
        
        Returns:
            Predicted emotion name and confidence
        """
        # Preprocess
        input_tensor = preprocess_face_for_inference(face_image)
        input_tensor = input_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_idx = predicted.item()
            confidence_score = confidence.item()
        
        # Add to history for smoothing
        self.prediction_history.append(predicted_idx)
        
        # Get smoothed prediction (mode of recent predictions)
        if len(self.prediction_history) >= self.smoothing_window:
            smoothed_idx = max(set(self.prediction_history), key=self.prediction_history.count)
        else:
            smoothed_idx = predicted_idx
        
        emotion_name = get_emotion_name(smoothed_idx)
        
        return emotion_name, confidence_score

def draw_emotion_label(frame, emotion, confidence, bbox):
    """
    Draw emotion label on frame.
    
    Args:
        frame: Input frame
        emotion: Emotion name
        confidence: Confidence score
        bbox: Bounding box [x, y, width, height]
    """
    x, y, w, h = bbox
    
    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Prepare label text
    label = f'{emotion} ({confidence:.2f})'
    
    # Calculate text size
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    
    # Draw label background
    label_y = max(y - 10, text_height + 10)
    cv2.rectangle(frame,
                  (x, label_y - text_height - 5),
                  (x + text_width + 5, label_y + baseline),
                  (0, 255, 0),
                  -1)
    
    # Draw label text
    cv2.putText(frame, label,
                (x + 2, label_y),
                font, font_scale,
                (0, 0, 0),
                thickness)

def main():
    parser = argparse.ArgumentParser(description='Real-time emotion recognition from webcam')
    parser.add_argument('--model_path', type=str, default='models/emotion_model.pth',
                        help='Path to trained model (default: models/emotion_model.pth)')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index (default: 0)')
    parser.add_argument('--smoothing', type=int, default=5,
                        help='Number of predictions to average (default: 5)')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Initialize face detector
    face_detector = FaceDetector()
    
    # Initialize emotion predictor
    try:
        predictor = EmotionPredictor(args.model_path, device, smoothing_window=args.smoothing)
    except FileNotFoundError:
        print(f'Error: Model file not found at {args.model_path}')
        print('Please train the model first using train.py')
        return
    except KeyError as e:
        print(f'Error: Invalid model checkpoint format. Missing key: {e}')
        print('The model file may be corrupted or from a different version.')
        return
    except Exception as e:
        print(f'Error loading model: {e}')
        print(f'Please ensure {args.model_path} is a valid trained model.')
        return
    
    # Open webcam
    print(f'\nAttempting to open camera {args.camera}...')
    cap = cv2.VideoCapture(args.camera)
    
    if not cap.isOpened():
        print(f'\n❌ Error: Could not open camera {args.camera}')
        print('\nTroubleshooting steps:')
        print('1. Check camera permissions:')
        print('   - macOS: System Settings > Privacy & Security > Camera')
        print('   - Grant permission to Terminal or your Python IDE')
        print('2. Try a different camera index:')
        print('   - Run: python inference_webcam.py --camera 1')
        print('   - Or: python inference_webcam.py --camera 2')
        print('3. Check if another app is using the camera')
        print('4. Restart your terminal/IDE after granting permissions')
        
        # Try to get more info
        print(f'\nChecking available cameras...')
        for i in range(3):
            test_cap = cv2.VideoCapture(i)
            if test_cap.isOpened():
                print(f'  ✓ Camera {i} is available')
                test_cap.release()
            else:
                print(f'  ✗ Camera {i} is not available')
        
        return
    
    print('\nWebcam started. Press "q" to quit.')
    print('Make sure your face is visible in the camera.\n')
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print('Error: Failed to read frame')
            break
        
        # Detect faces
        faces = face_detector.detect_faces(frame)
        
        # Process each detected face
        for face in faces:
            # Extract face
            face_crop = face_detector.extract_face(frame, face)
            
            if face_crop is not None and face_crop.size > 0:
                # Predict emotion
                emotion, confidence = predictor.predict(face_crop)
                
                # Draw result
                draw_emotion_label(frame, emotion, confidence, face['box'])
        
        # Display frame
        cv2.imshow('Emotion Recognition', frame)
        
        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print('\nWebcam closed.')

if __name__ == '__main__':
    main()
