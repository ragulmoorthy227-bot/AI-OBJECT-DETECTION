import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIG ---
MODEL_PATH = "yolo11n.pt"   # choose the right variant you downloaded
CAM_INDEX = 0
# ----------------

# Load YOLO11 model
model = YOLO(MODEL_PATH)

# Open camera
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("Error: could not open camera index", CAM_INDEX)
    exit(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run inference
    results = model(frame)

    # Annotate frame
    annotated = results[0].plot()  # the first result, uses Ultralytics built-in plot

    # Show
    cv2.imshow("YOLO11 Live Detection", annotated)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
