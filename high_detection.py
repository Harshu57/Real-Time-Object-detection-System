#!/usr/bin/env python3
"""
High Detection Mode - Maximum Object Detection
This script uses aggressive settings to detect as many objects as possible
"""

import sys
from pathlib import Path

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent))

from src.detector import YOLOv11Detector
from src import utils
import cv2
import time

def high_detection_webcam():
    """Run webcam detection with maximum object detection settings."""
    print("=" * 60)
    print("HIGH DETECTION MODE - Maximum Object Detection")
    print("=" * 60)
    print("Settings:")
    print("- Confidence Threshold: 0.15 (very low for more detections)")
    print("- NMS Threshold: 0.35 (allows closer objects)")
    print("- Model: YOLOv8n (optimized for speed)")
    print("=" * 60)
    
    # Initialize detector with aggressive settings
    detector = YOLOv11Detector(
        model_path="yolov8n.pt",
        confidence_threshold=0.15,  # Very low threshold
        nms_threshold=0.35,         # Better overlap handling
        use_tta=False,              # Disable TTA for speed
        calibration_factor=0.8      # Slightly lower calibration
    )
    
    # Use the main webcam detection method from the detector class.
    # It will automatically use the aggressive settings defined above.
    detector.detect_webcam(
        webcam_index=0,
        fullscreen=False
    )
    print("\nHigh Detection Mode completed!")

def main():
    """Main function."""
    try:
        high_detection_webcam()
    except KeyboardInterrupt:
        print("\nHigh detection mode stopped by user")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
