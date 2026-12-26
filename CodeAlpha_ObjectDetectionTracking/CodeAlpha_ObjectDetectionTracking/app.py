import argparse
import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

parser = argparse.ArgumentParser(description="YOLOv8 detection with Deep SORT tracking")
parser.add_argument("--source", default="0", help="webcam index or video file path")
parser.add_argument("--conf", type=float, default=0.4)
args = parser.parse_args()

model = YOLO("yolov8n.pt")  # downloads on first run
tracker = DeepSort(max_age=30, n_init=3)
video = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
if not video.isOpened():
    raise SystemExit(f"Could not open video source: {args.source}")

while True:
    ok, frame = video.read()
    if not ok:
        break
    detections = []
    for box in model(frame, conf=args.conf, verbose=False)[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf), model.names[int(box.cls)]))

    for track in tracker.update_tracks(detections, frame=frame):
        if not track.is_confirmed() or track.time_since_update > 0:
            continue
        x1, y1, x2, y2 = map(int, track.to_ltrb())
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(frame, f"{track.get_det_class()} ID {track.track_id}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    cv2.imshow("Detection and tracking (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
