import cv2
import json
from ultralytics import YOLO
from seat_logic import check_seat_status

model = YOLO("yolov8n.pt")
model.to("cpu")

with open("data/seats.json") as f:
    seats = json.load(f)

cap = cv2.VideoCapture("http://192.168.0.103:8080/video")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Camera not opening")
    exit()

while True:
    print("Loop running")

    ret, frame = cap.read()

    if not ret:
        print("Frame lost... reconnecting")
        cap.release()
        cap = cv2.VideoCapture("http://192.168.0.103:8080/video")
        continue

    frame = cv2.resize(frame, (640, 480))

    results = model(frame)[0]

    persons = []

    for box in results.boxes.data.tolist():
        x1, y1, x2, y2, score, cls = box

        if int(cls) == 0:
            persons.append((x1, y1, x2, y2))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    occupied = 0

    for seat in seats:

        x1, y1, x2, y2 = seat

        expand_x = 40
        expand_y = 60

        ex1 = x1 - expand_x
        ey1 = y1 - expand_y
        ex2 = x2 + expand_x
        ey2 = y2 + expand_y

        taken = False

        for p in persons:

            px1, py1, px2, py2 = p

            inter_x1 = max(px1, ex1)
            inter_y1 = max(py1, ey1)
            inter_x2 = min(px2, ex2)
            inter_y2 = min(py2, ey2)

            if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                taken = True
                break

        if taken:
            occupied += 1
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(frame, "Occupied", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, "Free", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    free = len(seats) - occupied

    cv2.putText(frame, f"Total Seats: {len(seats)}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.putText(frame, f"Free Seats: {free}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Seat Occupancy AI", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()