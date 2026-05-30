from ultralytics import YOLO
import cv2
import time
import os

# Load YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Create detections folder if it doesn't exist
os.makedirs("detections", exist_ok=True)

# Open webcam
cap = cv2.VideoCapture(0)

# FPS calculation variables
frame_count = 0
start_time = time.time()

# To avoid saving hundreds of images
last_saved_time = 0

while True:

    success, frame = cap.read()

    if not success:
        print("Failed to access webcam.")
        break

    # Run YOLO detection
    results = model(frame)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Count persons
    person_count = 0

    for box in results[0].boxes:

        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]

        if class_name == "person":
            person_count += 1

    # Save image once per second if a person is detected
    current_time = time.time()

    if person_count > 0 and current_time - last_saved_time >= 1:

        filename = f"detections/{int(current_time)}.jpg"

        cv2.imwrite(filename, annotated_frame)

        print(f"Saved: {filename}")

        last_saved_time = current_time

    # FPS calculation
    frame_count += 1

    elapsed_time = time.time() - start_time

    fps = frame_count / elapsed_time if elapsed_time > 0 else 0

    # Display person count
    cv2.putText(
        annotated_frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    # Show video window
    cv2.imshow("Edge AI Object Detection", annotated_frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()