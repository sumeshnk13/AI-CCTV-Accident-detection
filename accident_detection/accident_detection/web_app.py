import cv2
from ultralytics import YOLO
from flask import Flask, render_template, Response

from accident_utils import detect_accident, check_collision
from patrol_config import GRID_PATROL_MAP, CCTV_GRID
from email_alert import send_email_alert


app = Flask(__name__)


# Load YOLO model once for the web app
model = YOLO("yolov8n.pt")


# Camera / grid / patrol configuration
CAMERA_ID = "CAM_02"
GRID_ID = CCTV_GRID[CAMERA_ID]
PATROL = GRID_PATROL_MAP[GRID_ID]


def generate_frames():
    """
    Video frame generator for Flask streaming endpoint.
    Processes each frame, runs YOLO, checks for accidents / collisions,
    and yields JPEG-encoded frames with bounding boxes.
    """
    cap = cv2.VideoCapture("sample_video.mp4")
    email_sent = False
    frame_index = 0
    WARMUP_FRAMES = 60  # don't send alerts in the very early part of the video
    collision_frames = 0  # how many consecutive frames we see a strong collision
    REQUIRED_COLLISION_FRAMES = 5  # need sustained contact before alert

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        # Optionally skip every other frame to reduce load
        if frame_index % 2 == 0:
            continue

        # Downscale frame for faster processing & streaming
        frame = cv2.resize(frame, (800, 450))

        # Run YOLO on the smaller frame
        results = model(frame)
        current_boxes = []

        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()

            for i, box in enumerate(boxes):
                cls = int(classes[i])

                # Vehicle classes: car, bike, bus, truck
                if cls in [2, 3, 5, 7]:
                    x1, y1, x2, y2 = map(int, box)
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)

                    # Keep history update (for future use) but don't rely on it for alert
                    _ = detect_accident(i, center)

                    # Default: draw green boxes for all vehicles
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    current_boxes.append((x1, y1, x2, y2))

        # Collision-based accident detection: require strong, sustained overlap
        collision_this_frame = False
        for i in range(len(current_boxes)):
            for j in range(i + 1, len(current_boxes)):
                if check_collision(current_boxes[i], current_boxes[j]):
                    collision_this_frame = True
                    # Highlight colliding vehicles in red
                    x1, y1, x2, y2 = current_boxes[i]
                    x1b, y1b, x2b, y2b = current_boxes[j]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.rectangle(frame, (x1b, y1b), (x2b, y2b), (0, 0, 255), 2)

        if collision_this_frame:
            collision_frames += 1
        else:
            collision_frames = 0

        # Only send email if collision is sustained for several frames
        if (
            collision_frames >= REQUIRED_COLLISION_FRAMES
            and not email_sent
            and frame_index > WARMUP_FRAMES
        ):
            print("\n🚨 COLLISION ALERT 🚨")
            print("Camera:", CAMERA_ID)
            print("Grid:", GRID_ID)
            print("Dispatch:", PATROL)
            send_email_alert(CAMERA_ID, GRID_ID, PATROL)
            email_sent = True

        # Encode frame as JPEG for streaming
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

    cap.release()


@app.route("/")
def index():
    # Main web page
    return render_template("index.html", camera_id=CAMERA_ID, grid_id=GRID_ID, patrol=PATROL)


@app.route("/video_feed")
def video_feed():
    # Video streaming route
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    # Run the web server
    app.run(host="0.0.0.0", port=5000, debug=False)


