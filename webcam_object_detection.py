#!/usr/bin/env python3
"""
Webcam Object Detection with YOLOv8 (accuracy-tunable)
- Uses your PC camera as the video source
- Draws bounding boxes, labels, and FPS
- Press 'q' to quit

Usage examples:
  python webcam_object_detection.py
  python webcam_object_detection.py --model yolov8s.pt --imgsz 960 --conf 0.35 --iou 0.6
  python webcam_object_detection.py --model yolov8m.pt --imgsz 1280 --conf 0.25 --tta
  python webcam_object_detection.py --camera 1

Notes:
- Larger models (s/m/l/x) and higher image sizes (e.g., 960 or 1280) improve accuracy at the cost of FPS.
- If objects are still misidentified and are NOT in COCO's 80 classes, you need a custom-trained model.
"""

import time
import sys
import cv2
import numpy as np
import argparse
import torch
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 webcam detector (accuracy-tunable)")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (lower = more detections)")
    p.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold (higher = fewer overlaps)")
    p.add_argument("--imgsz", type=int, default=960, help="Inference image size (e.g., 640, 960, 1280)")
    p.add_argument("--model", type=str, default="yolov8s.pt", help="Model weights (e.g., yolov8n/s/m/l/x.pt or custom.pt)")
    p.add_argument("--device", type=str, default=None, help="Device: 'cpu', 'cuda', '0', 'cuda:0' (auto if omitted)")
    p.add_argument("--tta", action="store_true", help="Enable test-time augmentation (slower, sometimes more accurate)")
    p.add_argument("--max-det", type=int, default=300, help="Maximum number of detections per image")
    p.add_argument("--width", type=int, default=1280, help="Camera capture width")
    p.add_argument("--height", type=int, default=720, help="Camera capture height")
    return p.parse_args()


def main():
    args = parse_args()

    # Select device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    # Try opening the camera
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {args.camera}. Try a different index like 1 or 2.")
        sys.exit(1)

    # Optional: set capture resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print(f"[INFO] Loading YOLOv8 model: {args.model} (this may download weights the first time)...")
    # model = YOLO(args.model)
    model = YOLO("runs/detect/train6/weights/best.pt")


    win_name = "YOLOv8 Webcam (press 'q' to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    # Warm-up with a dummy frame
    dummy = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    _ = model.predict(dummy, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                      device=device, augment=args.tta, max_det=args.max_det, verbose=False)

    overlay_info = f"{args.model} | imgsz={args.imgsz} | conf={args.conf} | iou={args.iou} | dev={device}"

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Frame grab failed, stopping.")
            break

        t0 = time.time()

        # Run inference
        results = model.predict(frame,
                                imgsz=args.imgsz,
                                conf=args.conf,
                                iou=args.iou,
                                device=device,
                                augment=args.tta,
                                max_det=args.max_det,
                                verbose=False)[0]

        # Draw results
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy().astype(int)
            clss = results.boxes.cls.cpu().numpy().astype(int)
            confs = results.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, p in zip(boxes, clss, confs):
                label = f"{results.names[c]} {p:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        fps = 1.0 / max(1e-6, time.time() - t0)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, overlay_info, (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow(win_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
