# main.py
# YOLOv8n HEAD HEATMAP + HEAD BOX (SPLIT SCREEN)
# Fully optimized for i3 + 8GB RAM

import cv2
import numpy as np
import threading
import queue
from ultralytics import YOLO
from scipy.ndimage import gaussian_filter

# ------------------------------
# SPEED SETTINGS
# ------------------------------
DOWNSCALE = 2.5
SKIP_FRAMES = 3
YOLO_IMGSZ = 320
ALPHA = 0.55
SIGMA = 10
QUEUE_MAX = 3
CONF_THRESH = 0.35

HEAD_RATIO = 0.25   # ✅ TOP 25% of person box = HEAD

# ------------------------------
# THREAD: VIDEO CAPTURE
# ------------------------------
class CaptureThread(threading.Thread):
    def __init__(self, q, stop_event):
        super().__init__(daemon=True)
        self.q = q
        self.stop_event = stop_event
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    def run(self):
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                break
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.q.put_nowait(frame)
                except:
                    pass
        self.cap.release()

# ------------------------------
# GAUSSIAN BLOB
# ------------------------------
def gaussian_splat(canvas, cx, cy, sigma):
    h, w = canvas.shape
    r = int(3 * sigma)
    x0, x1 = max(cx - r, 0), min(cx + r, w)
    y0, y1 = max(cy - r, 0), min(cy + r, h)

    if x1 <= x0 or y1 <= y0:
        return

    xs = np.arange(x0, x1)
    ys = np.arange(y0, y1)
    xv, yv = np.meshgrid(xs, ys)

    kernel = np.exp(-((xv - cx)**2 + (yv - cy)**2) / (2 * sigma**2))
    canvas[y0:y1, x0:x1] += kernel

# ------------------------------
# YOLO PARSER
# ------------------------------
def parse_yolo(result):
    boxes = []
    classes = []

    if not hasattr(result, "boxes"):
        return boxes, classes

    b = result.boxes
    xyxy = b.xyxy.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(int)

    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i][:4]
        boxes.append([x1, y1, x2, y2])
        classes.append(cls[i])

    return boxes, classes

# ------------------------------
# MAIN FUNCTION
# ------------------------------
def main():
    print("Loading YOLOv8n...")
    model = YOLO("yolov8n.pt")

    q = queue.Queue(maxsize=QUEUE_MAX)
    stop_event = threading.Event()

    cap_thread = CaptureThread(q, stop_event)
    cap_thread.start()

    frame_idx = 0
    heat_accum = None
    last_head_count = 0
    last_heads = []

    print("Running YOLO HEAD MODE... Press Q to stop")

    while not stop_event.is_set():

        try:
            frame = q.get(timeout=1)
        except:
            continue

        frame_idx += 1
        H, W = frame.shape[:2]

        # ---------------------- #
        # DOWNSCALE FOR YOLO
        # ---------------------- #
        small_h = int(H / DOWNSCALE)
        small_w = int(W / DOWNSCALE)
        small = cv2.resize(frame, (small_w, small_h))

        head_count = last_head_count
        detections = []

        # ---------------------- #
        # YOLO RUN (SKIP FRAMES)
        # ---------------------- #
        if frame_idx % (SKIP_FRAMES + 1) == 0:

            result = model.predict(
                small,
                imgsz=YOLO_IMGSZ,
                conf=CONF_THRESH,
                verbose=False
            )[0]

            boxes, classes = parse_yolo(result)

            head_count = 0
            detections.clear()
            last_heads.clear()

            for i, b in enumerate(boxes):
                if classes[i] == 0:  # PERSON
                    x1, y1, x2, y2 = b
                    h = y2 - y1

                    # ✅ TAKE ONLY TOP PART AS HEAD
                    hy2 = y1 + int(h * HEAD_RATIO)

                    cx = int((x1 + x2) // 2)
                    cy = int((y1 + hy2) // 2)

                    detections.append((cx, cy))
                    last_heads.append((x1, y1, x2, hy2))
                    head_count += 1

            last_head_count = head_count

            # ---------------------- #
            # HEATMAP GENERATION
            # ---------------------- #
            canvas = np.zeros((small_h, small_w), dtype=np.float32)
            sigma_adj = SIGMA / DOWNSCALE

            for (cx, cy) in detections:
                gaussian_splat(canvas, cx, cy, sigma_adj)

            canvas = gaussian_filter(canvas, sigma=1)

            if heat_accum is None:
                heat_accum = canvas
            else:
                heat_accum = heat_accum * 0.7 + canvas * 0.3

            heatmap = heat_accum

        else:
            heatmap = heat_accum if heat_accum is not None else np.zeros((small_h, small_w), dtype=np.float32)
            head_count = last_head_count

        # ---------------------- #
        # HEATMAP SIDE (LEFT)
        # ---------------------- #
        if heatmap.max() > 0:
            heat_uint = (heatmap / heatmap.max() * 255).astype(np.uint8)
        else:
            heat_uint = heatmap.astype(np.uint8)

        heat_full = cv2.resize(heat_uint, (W, H))
        heat_col = cv2.applyColorMap(heat_full, cv2.COLORMAP_JET)
        heat_overlay = cv2.addWeighted(frame, 1 - ALPHA, heat_col, ALPHA, 0)

        cv2.putText(heat_overlay, f"HEAD COUNT: {head_count}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (255, 255, 255), 3)

        # ---------------------- #
        # HEAD BOX SIDE (RIGHT)
        # ---------------------- #
        box_view = frame.copy()

        scale_x = W / small_w
        scale_y = H / small_h

        for (x1, y1, x2, y2) in last_heads:
            fx1 = int(x1 * scale_x)
            fy1 = int(y1 * scale_y)
            fx2 = int(x2 * scale_x)
            fy2 = int(y2 * scale_y)

            cv2.rectangle(box_view, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)

        cv2.putText(box_view, f"HEAD COUNT: {head_count}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 3)

        # ---------------------- #
        # SPLIT SCREEN
        # ---------------------- #
        combined = np.hstack((heat_overlay, box_view))
        combined = cv2.resize(combined, (1280, 360))

        cv2.imshow("YOLOv8n HEAD HEATMAP | YOLO HEAD BOX", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break

    stop_event.set()
    cap_thread.join()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
