"""
Dataset validation script for emotion recognition.
Checks dataset structure, file formats, and provides statistics.
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

# Expected emotion classes
EMOTION_CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Allowed image extensions
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

def validate_dataset_structure(data_dir='data'):
    """
    Validate that dataset follows the required structure.
    
    Args:
        data_dir: Path to data directory
    
    Returns:
        tuple: (is_valid, errors, warnings, stats)
    """
    errors = []
    warnings = []
    stats = defaultdict(lambda: {'train': 0, 'val': 0})
    
    data_path = Path(data_dir)
    
    if not data_path.exists():
        errors.append(f"Data directory '{data_dir}' does not exist")
        return False, errors, warnings, stats
    
    # Check train and val directories
    train_dir = data_path / 'train'
    val_dir = data_path / 'val'
    
    if not train_dir.exists():
        errors.append("'train' directory is missing")
    if not val_dir.exists():
        errors.append("'val' directory is missing")
    
    if errors:
        return False, errors, warnings, stats
    
    # Check each emotion class in train
    for emotion in EMOTION_CLASSES:
        train_emotion_dir = train_dir / emotion
        val_emotion_dir = val_dir / emotion
        
        if not train_emotion_dir.exists():
            errors.append(f"Missing train/{emotion}/ directory")
        if not val_emotion_dir.exists():
            errors.append(f"Missing val/{emotion}/ directory")
        
        # Count images in train
        if train_emotion_dir.exists():
            train_images = [f for f in train_emotion_dir.iterdir() 
                          if f.is_file() and f.suffix in ALLOWED_EXTENSIONS]
            stats[emotion]['train'] = len(train_images)
            
            if len(train_images) < 100:
                warnings.append(f"train/{emotion}/ has only {len(train_images)} images (recommended: 100+)")
            
            # Check for invalid file types
            invalid_files = [f for f in train_emotion_dir.iterdir() 
                           if f.is_file() and f.suffix not in ALLOWED_EXTENSIONS]
            if invalid_files:
                warnings.append(f"train/{emotion}/ contains non-image files: {[f.name for f in invalid_files[:5]]}")
        
        # Count images in val
        if val_emotion_dir.exists():
            val_images = [f for f in val_emotion_dir.iterdir() 
                         if f.is_file() and f.suffix in ALLOWED_EXTENSIONS]
            stats[emotion]['val'] = len(val_images)
            
            if len(val_images) < 10:
                warnings.append(f"val/{emotion}/ has only {len(val_images)} images (recommended: 10+)")
            
            # Check for invalid file types
            invalid_files = [f for f in val_emotion_dir.iterdir() 
                           if f.is_file() and f.suffix not in ALLOWED_EXTENSIONS]
            if invalid_files:
                warnings.append(f"val/{emotion}/ contains non-image files: {[f.name for f in invalid_files[:5]]}")
    
    is_valid = len(errors) == 0
    
    return is_valid, errors, warnings, stats

def print_dataset_report(data_dir='data'):
    """Print a formatted dataset validation report."""
    is_valid, errors, warnings, stats = validate_dataset_structure(data_dir)
    
    print("=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)
    print()
    
    if is_valid:
        print("✓ Dataset structure is valid!")
    else:
        print("✗ Dataset structure has errors:")
        for error in errors:
            print(f"  - {error}")
    
    print()
    print("Dataset Statistics:")
    print("-" * 60)
    print(f"{'Emotion':<12} {'Train':<10} {'Val':<10} {'Total':<10}")
    print("-" * 60)
    
    total_train = 0
    total_val = 0
    
    for emotion in EMOTION_CLASSES:
        train_count = stats[emotion]['train']
        val_count = stats[emotion]['val']
        total = train_count + val_count
        total_train += train_count
        total_val += val_count
        
        status = "✓" if train_count >= 100 and val_count >= 10 else "⚠"
        print(f"{status} {emotion:<10} {train_count:<10} {val_count:<10} {total:<10}")
    
    print("-" * 60)
    print(f"{'TOTAL':<12} {total_train:<10} {total_val:<10} {total_train + total_val:<10}")
    print()
    
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  ⚠ {warning}")
        print()
    
    if is_valid:
        print("Dataset is ready for training!")
        if total_train < 700:  # 7 classes * 100
            print("  Note: Consider adding more training images for better results.")
    else:
        print("Please fix the errors above before training.")
    
    print("=" * 60)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Validate emotion recognition dataset')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Path to data directory (default: data)')
    args = parser.parse_args()
    
    print_dataset_report(args.data_dir)

if __name__ == '__main__':
    main()
