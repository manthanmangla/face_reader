"""
MobileNetV2-based emotion recognition model.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import ssl

# Fix SSL certificate verification for model downloads
ssl._create_default_https_context = ssl._create_unverified_context

class EmotionNet(nn.Module):
    """MobileNetV2-based emotion classification model."""
    
    def __init__(self, num_classes=7, freeze_backbone=True):
        """
        Initialize emotion recognition model.
        
        Args:
            num_classes: Number of emotion classes (default: 7)
            freeze_backbone: Whether to freeze MobileNetV2 backbone weights
        """
        super(EmotionNet, self).__init__()
        
        # Load pretrained MobileNetV2
        # Use weights parameter instead of deprecated pretrained
        try:
            mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        except Exception:
            # Fallback for older torchvision versions
            mobilenet = models.mobilenet_v2(pretrained=True)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in mobilenet.parameters():
                param.requires_grad = False
        
        # Extract features (remove classifier)
        self.features = mobilenet.features
        
        # Custom classifier for emotion recognition
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(mobilenet.last_channel, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        # Initialize classifier weights
        self._initialize_classifier()
    
    def _initialize_classifier(self):
        """Initialize classifier weights."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass."""
        # Extract features
        x = self.features(x)
        
        # Global average pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        # Classify
        x = self.classifier(x)
        
        return x
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True
