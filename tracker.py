import os
import time
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

import threading
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# ────────────────────────────── CONFIGURATION ──────────────────────────────
# Ensure models are available in the same directory or system path
OUTPUT_FOLDER = "static/outputs/temp"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.environ["YOLO_VERBOSE"] = "False"

# ────────────────────────────── SINGLETON MODELS ──────────────────────────────
_model_lock = threading.Lock()
YOLO11N_MODEL = None
YOLO11X_MODEL = None
FRCNN_MODEL = None

# Determine the correct device once
# Use CUDA for GPU acceleration if available, otherwise use CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Tracking models will run on: {DEVICE}")

def _load_model_singleton(model_path, model_name, initializer=None):
    """Generic, thread-safe model loading function."""
    global YOLO11N_MODEL, YOLO11X_MODEL, FRCNN_MODEL
    
    model_ptr = None
    if model_name == "yolo11n": model_ptr = YOLO11N_MODEL
    elif model_name == "yolo11x": model_ptr = YOLO11X_MODEL
    elif model_name == "frcnn": model_ptr = FRCNN_MODEL

    if model_ptr is None:
        with _model_lock:
            # Re-check after acquiring lock
            if (model_name == "yolo11n" and YOLO11N_MODEL is None) or \
               (model_name == "yolo11x" and YOLO11X_MODEL is None) or \
               (model_name == "frcnn" and FRCNN_MODEL is None):
                
                print(f"Loading {model_path} ({model_name})... This may take a moment.")
                
                try: 
                    if model_name.startswith("yolo"):
                        # Path now includes the 'weights/' folder prefix
                        model = YOLO(model_path) 
                    elif model_name == "frcnn":
                        model = initializer()
                        
                    model.to(DEVICE)
                    model.eval() # Set to evaluation mode for inference

                    # Assign to global variable
                    if model_name == "yolo11n": YOLO11N_MODEL = model
                    elif model_name == "yolo11x": YOLO11X_MODEL = model
                    elif model_name == "frcnn": FRCNN_MODEL = model
                    print(f"{model_name} loaded successfully.")
                except Exception as e:
                    print(f"Error loading model {model_path}: {e}")
                    raise RuntimeError(f"Failed to load required model {model_path}. Check file location.")

    # Return the correct global variable reference
    if model_name == "yolo11n": return YOLO11N_MODEL
    elif model_name == "yolo11x": return YOLO11X_MODEL
    elif model_name == "frcnn": return FRCNN_MODEL

def get_yolo11n():
    """Loads YOLO11n model from the 'weights' directory."""
    return _load_model_singleton("weights/yolo11n.pt", "yolo11n") 

def get_yolo11x():
    """Loads YOLO11x model from the 'weights' directory."""
    return _load_model_singleton("weights/yolo11x.pt", "yolo11x")

def get_faster_rcnn():
    """Loads Faster R-CNN ResNet50-FPN model."""
    # Using torchvision's pre-trained model
    initializer = lambda: fasterrcnn_resnet50_fpn(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    )
    return _load_model_singleton("frcnn_resnet50_fpn", "frcnn", initializer)


# ────────────────────────────── HELPER FUNCTIONS ──────────────────────────────

def _iou(boxA, boxB):
    """
    Calculates the Intersection over Union of two bounding boxes (ltrb format).
    Used for initial bounding box selection.
    """
    x1 = max(boxA[0], boxB[0])
    y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2])
    y2 = min(boxA[3], boxB[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    union_area = areaA + areaB - inter_area
    return inter_area / float(union_area + 1e-6) if union_area > 0 else 0

def extract_frame(video_path, choice="first"):
    """Extracts a single frame from a video for preview."""
    cap = cv2.VideoCapture(str(Path(video_path)))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Video has no frames")

    # Select frame index
    frame_idx = 0 if choice == "first" else np.random.randint(0, total_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError("Failed to extract frame")

    frame_path = os.path.join(OUTPUT_FOLDER, f"{Path(video_path).stem}_preview_frame{frame_idx}.jpg")
    cv2.imwrite(frame_path, frame)
    return frame_path

def detect_image(image_path, prompt=None, conf=0.15, return_boxes=False, output_path=None):
    """
    Detects objects in a single image using YOLO11x for preview.
    """
    model = get_yolo11x()
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Set imgsz=640 for standard YOLO input size
    results = model(img, conf=conf, imgsz=640, verbose=False)[0]
    boxes_list = []

    for r in results.boxes:
        label = model.names[int(r.cls[0])]
        if prompt and prompt.strip() and prompt.lower() not in label.lower():
            continue
            
        x1, y1, x2, y2 = map(int, r.xyxy[0])
        conf_score = float(r.conf[0])
        
        # Drawing bounding boxes for the preview
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        boxes_list.append({"label": label, "bbox": [x1, y1, x2, y2], "conf": conf_score})

    out_path = output_path or os.path.join(OUTPUT_FOLDER, Path(image_path).name)
    cv2.imwrite(out_path, img)

    if return_boxes:
        return out_path, len(boxes_list), boxes_list
    return out_path, len(boxes_list)

def detect_frame_for_preview(video_path, choice="first", conf=0.1):
    """Combines frame extraction and detection for a video preview."""
    frame_path = extract_frame(video_path, choice)
    return detect_image(frame_path, conf=conf, return_boxes=True)


# ────────────────────────────── MAIN TRACKING ENGINE ──────────────────────────────

def _core_tracking(video_path, model_type="yolo11n", 
                    selected_boxes=None, selected_labels=None,
                    conf=0.5, progress_callback=None, output_path=None,
                    # Custom tuning parameters for speed/accuracy
                    ds_max_age=10, ds_n_init=2):
    
    # Initialize DeepSORT tracker with custom parameters
    _tracker = DeepSort(max_age=ds_max_age, n_init=ds_n_init)
    
    # --- Model Selection and Setup ---
    if model_type == "yolo11n":
        model = get_yolo11n()
        imgsz = 640
    elif model_type == "yolo11x":
        model = get_yolo11x()
        imgsz = 640
    elif model_type == "frcnn":
        model = get_faster_rcnn()
        imgsz = None 
        # Helper function for Faster R-CNN detection output conversion
        def frcnn_detect(frame_tensor, model, conf_threshold, scale=1.0):
            with torch.no_grad():
                predictions = model([frame_tensor.to(DEVICE)])[0]
            
            detections = []
            for box, score, label_idx in zip(predictions['boxes'], predictions['scores'], predictions['labels']):
                if score >= conf_threshold:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    
                    if scale < 1.0:
                        x1 = int(x1 / scale)
                        y1 = int(y1 / scale)
                        x2 = int(x2 / scale)
                        y2 = int(y2 / scale)

                    detections.append(((x1, y1, x2 - x1, y2 - y1), float(score), str(int(label_idx)), None))
            return detections
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    selected_labels = set(selected_labels or [])
    selected_track_ids = set()

    # --- Video I/O Setup ---
    video_path = str(Path(video_path).resolve())
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # <--- TEMPORARY DEBUG PRINT START --->
    print(f"\n--- DEBUG Video Check ---")
    print(f"Video File Path: {video_path}")
    print(f"Total Frames Reported by OpenCV: {total_frames}")
    print(f"Frame Size: {width}x{height}, FPS: {fps}")
    print(f"-------------------------\n")
    # <--- TEMPORARY DEBUG PRINT END --->
    
    # Crucial check: if total_frames is 0, OpenCV failed to open the file correctly
    if total_frames <= 0:
        # Raise an error that the calling thread (in app.py) will catch
        raise ValueError(f"OpenCV failed to read video properties. Total frames is 0 or less. Check file {video_path} and OpenCV codecs.")


    if output_path is None:
        output_path = f"static/outputs/tracked_outputs/{Path(video_path).stem}_{model_type}_tracked.mp4"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))


    frame_idx = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Image Preprocessing / Optimization (Scaling for Speed)
        scale = 1.0
        proc_frame = frame
        
        # Rescale the frame if it's too large, to speed up detection
        if max(width, height) > 960:
            scale = 960 / max(width, height)
            proc_w = int(width * scale)
            proc_h = int(height * scale)
            proc_frame = cv2.resize(frame, (proc_w, proc_h))
            

        # 2. Run Detection
        detections = []
        if model_type.startswith("yolo"):
            # YOLO detection path
            results = model(proc_frame, conf=conf, imgsz=imgsz, verbose=False)[0]
            for box in results.boxes:
                label = model.names[int(box.cls[0])]
                if selected_labels and label not in selected_labels:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Rescale coordinates back to original frame size (if scaled)
                if scale < 1.0:
                    x1 = int(x1 / scale)
                    y1 = int(y1 / scale)
                    x2 = int(x2 / scale)
                    y2 = int(y2 / scale)
                
                # DeepSORT input format: (x_tl, y_tl, w, h), confidence, class_label, embedding_data
                detections.append(((x1, y1, x2 - x1, y2 - y1), float(box.conf[0]), label, None))
                
        elif model_type == "frcnn":
            # Faster R-CNN detection path
            frame_tensor = torch.from_numpy(proc_frame).permute(2, 0, 1).float() / 255.0 
            detections = frcnn_detect(frame_tensor, model, conf, scale)
            

        # 3. Update DeepSORT Tracker (DeepSORT uses Re-ID and Kalman Filter)
        tracks = _tracker.update_tracks(detections, frame=frame)

        # 4. Match and Draw Tracks (Smoothing via Kalman Filter trajectory)
        for track in tracks:
            # Only consider confirmed tracks for drawing (n_init filter)
            if not track.is_confirmed():
                continue
            
            # Bounding box in LTRB format (x1, y1, x2, y2)
            ltrb = [int(v) for v in track.to_ltrb()]
            tid = track.track_id
            
            # --- Initial Selection Logic (for matching against user-clicked boxes) ---
            if tid not in selected_track_ids:
                 if selected_labels and track.det_class in selected_labels:
                     selected_track_ids.add(tid)
                 elif selected_boxes:
                     # Match track against user-selected initial boxes
                     for init_box in selected_boxes:
                         if _iou(ltrb, init_box) > 0.3:
                             selected_track_ids.add(tid)
                             break

            # Draw only selected tracks
            if tid in selected_track_ids:
                x1, y1, x2, y2 = ltrb
                label = track.det_class
                    
                # Drawing: Red box and Track ID label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"{label} [{track.track_id}]", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        out.write(frame)
        frame_idx += 1
        if progress_callback:
            progress_callback(frame_idx, total_frames)

    cap.release()
    out.release()
    print(f"Tracking finished → {output_path} | {frame_idx}/{total_frames} frames | {int(time.time() - start_time)}s")
    return output_path

# ────────────────────────────── PUBLIC TRACKING FUNCTIONS ──────────────────────────────

def track_yolo11n_fast(video_path, selected_boxes=None, selected_labels=None, conf=0.5, progress_callback=None, output_path=None):
    """Fastest Mode: YOLO11n + Aggressive DeepSORT Tuning (Reduced max_age=8)."""
    return _core_tracking(video_path, model_type="yolo11n", selected_boxes=selected_boxes,
                          selected_labels=selected_labels, conf=conf, progress_callback=progress_callback,
                          output_path=output_path, ds_max_age=8, ds_n_init=2)

def track_yolo11x_accurate(video_path, selected_boxes=None, selected_labels=None, conf=0.4, progress_callback=None, output_path=None):
    """Highest Accuracy Mode: YOLO11x + Stable DeepSORT Tuning (Increased max_age=20)."""
    return _core_tracking(video_path, model_type="yolo11x", selected_boxes=selected_boxes,
                          selected_labels=selected_labels, conf=conf, progress_callback=progress_callback,
                          output_path=output_path, ds_max_age=20, ds_n_init=3)

def track_fasterrcnn_deepsort(video_path, selected_boxes=None, selected_labels=None, conf=0.7, progress_callback=None, output_path=None):
    """Faster R-CNN Mode: High precision detection + Balanced DeepSORT."""
    return _core_tracking(video_path, model_type="frcnn", selected_boxes=selected_boxes,
                          selected_labels=selected_labels, conf=conf, progress_callback=progress_callback,
                          output_path=output_path, ds_max_age=15, ds_n_init=3)