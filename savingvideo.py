from ultralytics import YOLO
import cv2
import easyocr
import numpy as np
import time
from collections import deque

# ----------------- USER CONFIG -----------------
VIDEO_SOURCE = r"video file\video.mp4"
YOLO_WEIGHTS = r"Training\runs\detect\train3\weights\best.pt"
USE_GPU_FOR_OCR = False
DETECTION_CONF_THRESH = 0.35
IOU_MATCH_THRESH = 0.45
CONFIRM_FRAMES = 3
OCR_MIN_CONF = 0.3
OUTPUT_VIDEO = "video file\output_video.mp4"
MAX_TRACK_AGE = 20
DISPLAY_PLATE_CONF = 0.40   # only show plates >= 40%
# ------------------------------------------------

# load models
reader = easyocr.Reader(['en'], gpu=USE_GPU_FOR_OCR)
model = YOLO(YOLO_WEIGHTS)

# helper functions
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

# Simple tracker using IoU
class SimpleTrack:
    def __init__(self, box, cls_name, frame_id, track_id):
        self.box = box
        self.cls = cls_name
        self.last_seen = frame_id
        self.track_id = track_id
        self.age = 0
        self.ocr_history = deque(maxlen=12)
        self.confirmed_plate = None  # (plate, confidence)

    def update(self, box, frame_id):
        self.box = box
        self.last_seen = frame_id
        self.age = 0

    def add_ocr(self, text, conf):
        if text is None:
            return
        self.ocr_history.append((text, conf))

        texts = [t for t, c in self.ocr_history if t is not None]
        if not texts:
            return
        best_text = max(set(texts), key=texts.count)
        avg_conf = np.mean([c for t, c in self.ocr_history if t == best_text])

        # only update if better than before
        if avg_conf >= OCR_MIN_CONF:
            if self.confirmed_plate is None or avg_conf > self.confirmed_plate[1]:
                self.confirmed_plate = (best_text, float(avg_conf))


# main
def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Cannot open video source:", VIDEO_SOURCE)
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    out_writer = None
    if OUTPUT_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    tracks = dict()
    next_track_id = 0
    frame_id = 0

    try:
        names = model.names
    except Exception:
        names = {}

    print("Processing video...")
    start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        # show progress
        if total_frames > 0:
            progress = (frame_id / total_frames) * 100
            print(f"\rProcessing frame {frame_id}/{total_frames} ({progress:.1f}%)", end="")
        else:
            print(f"\rProcessing frame {frame_id}", end="")

        results = model.predict(source=frame, imgsz=640, conf=DETECTION_CONF_THRESH, verbose=False)

        detections = []
        if len(results):
            r = results[0]
            if hasattr(r, 'boxes') and r.boxes is not None:
                for i in range(len(r.boxes)):
                    box_xyxy = r.boxes[i].xyxy.tolist()[0]
                    conf = float(r.boxes[i].conf.cpu().numpy().item())
                    cls_idx = int(r.boxes[i].cls.cpu().numpy().item())
                    cls_name = names.get(cls_idx, str(cls_idx))
                    detections.append({'box': [int(box_xyxy[0]), int(box_xyxy[1]),
                                               int(box_xyxy[2]), int(box_xyxy[3])],
                                       'conf': conf, 'cls': cls_name})

        # IoU matching
        assigned_tracks = set()
        assigned_dets = set()
        if detections and tracks:
            track_ids = list(tracks.keys())
            iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=float)
            for ti, tid in enumerate(track_ids):
                for di, det in enumerate(detections):
                    iou_matrix[ti, di] = iou(tracks[tid].box, det['box'])
            while True:
                ti, di = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                max_iou = iou_matrix[ti, di]
                if max_iou < IOU_MATCH_THRESH:
                    break
                tid = track_ids[ti]
                tracks[tid].update(detections[di]['box'], frame_id)
                assigned_tracks.add(tid)
                assigned_dets.add(di)
                iou_matrix[ti, :] = -1
                iou_matrix[:, di] = -1

        for di, det in enumerate(detections):
            if di in assigned_dets:
                continue
            tracks[next_track_id] = SimpleTrack(det['box'], det['cls'], frame_id, next_track_id)
            next_track_id += 1

        # aging
        to_delete = []
        for tid, tr in tracks.items():
            if tr.last_seen != frame_id:
                tr.age += 1
            if tr.age > MAX_TRACK_AGE:
                to_delete.append(tid)
        for tid in to_delete:
            del tracks[tid]

        # OCR per track
        for tid, tr in tracks.items():
            x1, y1, x2, y2 = tr.box
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(width-1, x2); y2 = min(height-1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            h, w = crop.shape[:2]
            if h == 0 or w == 0:
                continue
            if max(w, h) < 200:
                crop = cv2.resize(crop, (int(w*2), int(h*2)), interpolation=cv2.INTER_LINEAR)
            try:
                ocr_res = reader.readtext(crop, detail=1)
            except Exception:
                ocr_res = []
            best_text = None
            best_conf = 0.0
            for _, text, conf in ocr_res:
                if conf > best_conf:
                    best_conf = conf
                    best_text = text.strip()
            if best_text:
                tr.add_ocr(best_text, best_conf)

        # draw
        display = frame.copy()
        for tid, tr in tracks.items():
            x1, y1, x2, y2 = tr.box
            if tr.confirmed_plate and tr.confirmed_plate[1] >= DISPLAY_PLATE_CONF:
                plate_text, pc = tr.confirmed_plate
                label = f"{plate_text}"  # ONLY plate number
                color = (0, 255, 0)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(display, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
                cv2.putText(display, label, (x1 + 3, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

        if out_writer:
            out_writer.write(display)

    elapsed = time.time() - start
    print(f"\nDone. Processed {frame_id} frames in {elapsed:.1f}s -- {frame_id/elapsed:.2f} FPS")
    cap.release()
    if out_writer:
        out_writer.release()

if __name__ == "__main__":
    main()
