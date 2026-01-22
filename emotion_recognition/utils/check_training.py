"""
Quick script to check training progress.
"""

import os
import sys

def check_training():
    """Check if training is running and show progress."""
    model_path = 'models/emotion_model.pth'
    
    if os.path.exists(model_path):
        import torch
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            epoch = checkpoint.get('epoch', 'unknown')
            val_acc = checkpoint.get('val_acc', 'unknown')
            print(f"✓ Model found!")
            print(f"  Last saved epoch: {epoch}")
            print(f"  Validation accuracy: {val_acc:.2f}%" if isinstance(val_acc, (int, float)) else f"  Validation accuracy: {val_acc}")
            file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
            print(f"  Model size: {file_size:.2f} MB")
        except Exception as e:
            print(f"Model file exists but couldn't read: {e}")
    else:
        print("⏳ Training in progress... Model not yet saved.")
        print("   (Model will be saved when validation accuracy improves)")
    
    # Check if training process is running
    import subprocess
    try:
        result = subprocess.run(['pgrep', '-f', 'train.py'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("\n✓ Training process is running")
        else:
            print("\n⚠ Training process not found (may have completed or crashed)")
    except:
        pass

if __name__ == '__main__':
    check_training()
