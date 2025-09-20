"""
Main entry point for the YOLOv11 Object Detection System.
Provides a command-line interface to run detection and training tasks.
"""

import sys
import argparse
from pathlib import Path

# Add src directory to path to allow for absolute imports
sys.path.append(str(Path(__file__).parent))

from src.detector import YOLOv11Detector
from src.trainer import YOLOv8Trainer
from src import config
from src import utils

def setup_parser():
    """
    Sets up the argument parser for the command-line interface.
    """
    parser = argparse.ArgumentParser(
        description="YOLOv11 Object Detection System.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # --- Detection Command ---
    p_detect = subparsers.add_parser("detect", help="Run detection on an image, video, or webcam feed.", formatter_class=argparse.RawTextHelpFormatter)
    p_detect.add_argument("mode", choices=["image", "video", "webcam", "batch"], help="The detection mode to run.")
    p_detect.add_argument("--input", "-i", type=str, help="Path to the input file or directory.")
    p_detect.add_argument("--output", "-o", type=str, help="Path to the output file or directory.")
    p_detect.add_argument("--model", "-m", type=str, default=str(config.MODEL_PATH), help="Path to the model weights file.")
    p_detect.add_argument("--conf", "-c", type=float, default=config.CONFIDENCE_THRESHOLD, help="Confidence threshold for detection.")
    p_detect.add_argument("--nms", type=float, default=config.NMS_THRESHOLD, help="NMS IOU threshold.")
    # Accuracy improvement features from app.py
    p_detect.add_argument("--ensemble-models", nargs='+', help="Paths to additional models for ensemble detection.")
    p_detect.add_argument("--show", "-s", action="store_true", help="Display the detection results in a window.")
    p_detect.add_argument("--tta", action="store_true", help="Enable Test-Time Augmentation for higher accuracy.")
    p_detect.add_argument("--calibration-factor", type=float, default=1.0, help="Confidence calibration factor.")
    p_detect.add_argument("--no-improve", action="store_true", help="Disable improved accuracy features (TTA, ensembling, calibration).")
    # Emotion detection features
    p_detect.add_argument("--emotion", action="store_true", help="Enable human emotion detection (works best with --show).")
    p_detect.add_argument("--basic-emotion", action="store_true", help="Use the basic, faster emotion detection model.")


    # Webcam specific features from app.py
    p_detect.add_argument("--webcam-index", type=int, default=config.WEBCAM_INDEX, help="Webcam device index.")
    p_detect.add_argument("--fullscreen", action="store_true", help="Display webcam in full screen.")
    p_detect.add_argument("--target-fps", type=int, default=config.TARGET_FPS, help="Target FPS for webcam detection.")
    p_detect.add_argument("--frame-skip", type=int, default=config.FRAME_SKIP, help="Frames to skip between detections.")

    # --- Training Command ---
    p_train = subparsers.add_parser("train", help="Train a new YOLOv8 model.")
    p_train.add_argument("--dataset", "-d", type=str, required=True, help="Path to the dataset config YAML file.")
    p_train.add_argument("--epochs", "-e", type=int, default=100, help="Number of training epochs.")
    p_train.add_argument("--batch", "-b", type=int, default=16, help="Batch size for training.")
    p_train.add_argument("--imgsz", type=int, default=640, help="Image size for training (e.g., 640).")
    p_train.add_argument("--model", "-m", type=str, default="yolov8n.pt", help="Base model to start training from (e.g., yolov8s.pt).")
    p_train.add_argument("--patience", type=int, default=50, help="Epochs to wait for no improvement before early stopping.")
    p_train.add_argument("--device", type=str, default="auto", help="Device to run on, e.g., 'cpu', '0', '0,1'.")

    # --- Validation Command ---
    p_validate = subparsers.add_parser("validate", help="Validate a trained model.")
    p_validate.add_argument("--model", "-m", type=str, required=True, help="Path to the trained model weights file to validate.")
    p_validate.add_argument("--dataset", "-d", type=str, required=True, help="Path to the dataset config YAML file for validation.")

    # --- Prepare Dataset Command ---
    p_prepare = subparsers.add_parser("prepare-dataset", help="Create the folder structure and config file for a new dataset.")
    p_prepare.add_argument("--name", type=str, required=True, help="Name for the new dataset (e.g., 'my_custom_dataset').")
    p_prepare.add_argument("--classes", nargs='+', required=True, help="List of class names for the dataset (e.g., 'person' 'car').")

    # --- New: Test System Command ---
    subparsers.add_parser("test", help="Run a series of tests to verify the system is set up correctly.")

    return parser

def handle_detection(args):
    """Handles all detection modes."""
    print("Initializing detector...")
    use_improved = not args.no_improve
    detector = YOLOv11Detector(
        model_path=args.model,
        confidence_threshold=args.conf,
        nms_threshold=args.nms,
        ensemble_models=args.ensemble_models if use_improved else None,
        use_tta=args.tta if use_improved else False,
        calibration_factor=args.calibration_factor if use_improved else 1.0,
        enable_emotion_detection=args.emotion,
        advanced_emotion=not args.basic_emotion
    )
    print("Detector initialized.")

    if args.mode == "image":
        if not args.input:
            print("Error: --input path is required for image mode.")
            return
        output_path = args.output or Path(config.OUTPUT_DIR) / f"detected_{Path(args.input).name}"
        result = detector.detect_image(args.input, output_path, show_result=args.show, use_improved_accuracy=use_improved)
        if "error" not in result:
            utils.print_detection_summary(
                result.get("total_detections", 0),
                result.get("processing_time", 0),
                result.get("input_path", ""),
                result.get("output_path", "")
            )

    elif args.mode == "video":
        if not args.input:
            print("Error: --input path is required for video mode.")
            return
        output_path = args.output or Path(config.OUTPUT_DIR) / f"detected_{Path(args.input).name}"
        result = detector.detect_video(args.input, output_path, show_result=args.show)
        if "error" not in result:
            utils.print_detection_summary(
                result.get("total_detections", 0),
                result.get("processing_time", 0),
                result.get("input_path", ""),
                result.get("output_path", "")
            )

    elif args.mode == "webcam":
        output_path = Path(args.output) if args.output else None
        detector.detect_webcam(
            webcam_index=args.webcam_index,
            output_path=output_path,
            fullscreen=args.fullscreen,
            target_fps=args.target_fps,
            frame_skip=args.frame_skip
        )

    elif args.mode == "batch":
        if not args.input:
            print("Error: --input directory is required for batch mode.")
            return
        output_dir = args.output or Path(config.OUTPUT_DIR) / "batch_output"
        results = detector.batch_detect_images(args.input, output_dir)
        if "error" not in results:
            print("\n--- Batch Processing Summary ---")
            for key, value in results.items():
                if isinstance(value, float):
                    print(f"{key.replace('_', ' ').title()}: {value:.2f}")
                else:
                    print(f"{key.replace('_', ' ').title()}: {value}")
            print("--------------------------------\n")
        else:
            print(f"Error during batch processing: {results['error']}")

def handle_training(args):
    """Handles the model training process."""
    print("Initializing trainer...")
    trainer = YOLOv8Trainer(base_model=args.model)
    print(f"Starting training with dataset: {args.dataset}")
    trainer.train_model(
        dataset_config=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        device=args.device
    )
    print("Training finished.")

def handle_prepare_dataset(args):
    """Handles the creation of a new dataset structure."""
    print(f"Preparing dataset structure for '{args.name}'...")
    trainer = YOLOv8Trainer()
    dataset_dir = trainer.prepare_dataset_structure(args.name)
    config_path = trainer.create_dataset_config(args.name, args.classes)
    print(f"\n✅ Dataset '{args.name}' created at: {dataset_dir}")
    print(f"✅ Dataset config file created at: {config_path}")
    print("\nNext steps:")
    print("1. Add your images to the 'images/train' and 'images/val' folders.")
    print("2. Add your YOLO format labels to the 'labels/train' and 'labels/val' folders.")
    print(f"3. Run training: python main.py train --dataset \"{config_path}\"")

def handle_validation(args):
    """Handles model validation."""
    print(f"Validating model: {args.model}")
    trainer = YOLOv8Trainer()
    results = trainer.validate_model(args.model, args.dataset)
    if results.get('success'):
        print("\n✅ Validation Completed!")
        metrics = results.get('metrics', {})
        print(f"   mAP50-95: {metrics.get('mAP50-95', 0):.4f}")
        print(f"   mAP50:    {metrics.get('mAP50', 0):.4f}")
        print(f"   Precision:  {metrics.get('precision', 0):.4f}")
        print(f"   Recall:     {metrics.get('recall', 0):.4f}")
    else:
        print(f"\n❌ Validation Failed: {results.get('error')}")

def handle_testing():
    """Runs the system test script."""
    print("Running system verification tests...")
    try:
        from test_system import main as run_tests
        run_tests()
    except ImportError:
        print("\nError: Could not import 'test_system.py'. Make sure it exists in the root directory.")

def main():
    """
    Main function to parse arguments and execute the requested command.
    """
    parser = setup_parser()
    args = parser.parse_args()

    try:
        if args.command == "detect":
            handle_detection(args)
        elif args.command == "train":
            handle_training(args)
        elif args.command == "prepare-dataset":
            handle_prepare_dataset(args)
        elif args.command == "validate":
            handle_validation(args)
        elif args.command == "test":
            handle_testing()
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        print("Please check your arguments and file paths.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())