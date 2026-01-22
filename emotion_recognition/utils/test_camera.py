"""
Test script to check camera availability and permissions.
"""

import cv2
import sys

def test_camera(camera_index=0):
    """Test if a camera is available and accessible."""
    print(f"Testing camera {camera_index}...")
    
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ Camera {camera_index} is NOT available")
        print("\nPossible reasons:")
        print("1. Camera permissions not granted")
        print("   - macOS: System Settings > Privacy & Security > Camera")
        print("   - Grant permission to Terminal or your Python IDE")
        print("2. Camera is being used by another application")
        print("3. Camera index is incorrect")
        return False
    
    # Try to read a frame
    ret, frame = cap.read()
    if not ret:
        print(f"⚠ Camera {camera_index} opened but cannot read frames")
        cap.release()
        return False
    
    print(f"✓ Camera {camera_index} is working!")
    print(f"  Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    
    cap.release()
    return True

def list_available_cameras(max_cameras=5):
    """List all available cameras."""
    print("Scanning for available cameras...\n")
    available = []
    
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"  Camera {i}: Available ({width}x{height})")
                available.append(i)
            cap.release()
        else:
            print(f"  Camera {i}: Not available")
    
    if available:
        print(f"\n✓ Found {len(available)} available camera(s): {available}")
        print(f"  Use: python inference_webcam.py --camera {available[0]}")
    else:
        print("\n❌ No cameras found!")
        print("\nTroubleshooting:")
        print("1. Check camera permissions in System Settings")
        print("2. Make sure no other app is using the camera")
        print("3. Try restarting your terminal/IDE after granting permissions")
    
    return available

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Test camera availability')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index to test (default: 0)')
    parser.add_argument('--list', action='store_true',
                        help='List all available cameras')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CAMERA TEST UTILITY")
    print("=" * 60)
    print()
    
    if args.list:
        list_available_cameras()
    else:
        test_camera(args.camera)
        print()
        print("To test other cameras:")
        print("  python utils/test_camera.py --camera 1")
        print("  python utils/test_camera.py --camera 2")
        print()
        print("To list all available cameras:")
        print("  python utils/test_camera.py --list")
