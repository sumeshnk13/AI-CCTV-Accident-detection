

import cv2
from ultralytics import YOLO
from accident_utils import detect_accident, check_collision
from patrol_config import GRID_PATROL_MAP, CCTV_GRID
from email_alert import send_email_alert

# Load YOLO model
model = YOLO("yolov8n.pt")

# Assign camera
CAMERA_ID = "CAM_02"
GRID_ID = CCTV_GRID[CAMERA_ID]
PATROL = GRID_PATROL_MAP[GRID_ID]

# Open video
cap = cv2.VideoCapture("sample_video.mp4")

email_sent = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    current_boxes = []

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()

        for i, box in enumerate(boxes):
            cls = int(classes[i])

            # vehicle classes
            if cls in [2, 3, 5, 7]:  # car, bike, bus, truck
                x1, y1, x2, y2 = map(int, box)
                center = ((x1+x2)//2, (y1+y2)//2)

                accident = detect_accident(i, center)

                color = (0, 255, 0)

                if accident:
                    color = (0, 0, 255)

                    if not email_sent:
                        print("\n🚨 ACCIDENT ALERT 🚨")
                        print("Camera:", CAMERA_ID)
                        print("Grid:", GRID_ID)
                        print("Dispatch:", PATROL)

                        send_email_alert(CAMERA_ID, GRID_ID, PATROL)
                        email_sent = True

                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

                current_boxes.append((x1,y1,x2,y2))

    # Collision detection
    for i in range(len(current_boxes)):
        for j in range(i+1, len(current_boxes)):
            if check_collision(current_boxes[i], current_boxes[j]):
                if not email_sent:
                    print("\n🚨 COLLISION ALERT 🚨")
                    send_email_alert(CAMERA_ID, GRID_ID, PATROL)
                    email_sent = True

    cv2.imshow("Accident Detection System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()