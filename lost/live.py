import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# LOAD YOLOv8n MODEL
# =========================
model = YOLO("yolov8n.pt")
print("✅ YOLOv8n Loaded")

# =========================
# LOAD TARGET IMAGE
# =========================
ref_img = cv2.imread("reference.jpg")

if ref_img is None:
    print("❌ reference.jpg NOT found!")
    exit()

ref_results = model(ref_img, conf=0.3)
ref_feature = None

# =========================
# EXTRACT TARGET APPEARANCE
# =========================
for r in ref_results:
    if r.boxes is None:
        continue

    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        if label == "person":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            ref_crop = ref_img[y1:y2, x1:x2]

            if ref_crop.size == 0:
                continue

            ref_crop = cv2.resize(ref_crop, (128, 256))
            ref_feature = ref_crop.flatten().astype(np.float32)
            ref_feature /= np.linalg.norm(ref_feature)
            break

if ref_feature is None:
    print("❌ No PERSON found in reference image!")
    exit()

print("✅ Target person loaded from image")

# =========================
# OPEN LIVE CAMERA
# =========================
cap = cv2.VideoCapture(0)
print("✅ Live camera started")

# =========================
# LIVE LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.3)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                crop = cv2.resize(crop, (128, 256))
                live_feature = crop.flatten().astype(np.float32)
                live_feature /= np.linalg.norm(live_feature)

                # ✅ YOLO-ONLY SIMILARITY MATCH
                similarity = float(np.dot(ref_feature, live_feature))

                color = (0, 0, 255)
                text = "Unknown"

                if similarity > 0.90:   # ✅ strict match
                    color = (0, 255, 0)
                    text = "✅ TARGET FOUND"
                    print("🚨 TARGET PERSON DETECTED!")

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, f"{text} ({similarity:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            color, 2)

    cv2.imshow("YOLO TARGET PERSON FINDER", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
