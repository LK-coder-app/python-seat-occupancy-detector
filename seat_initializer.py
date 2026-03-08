import cv2
from ultralytics import YOLO
import json

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("http://192.168.0.103:8080/video")

print("Initializing seats... Keep the room empty")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame lost... reconnecting")
        cap.release()
        cap = cv2.VideoCapture("http://192.168.0.103:8080/video")
        continue

    # Reduce lag
    frame = cv2.resize(frame,(640,480))
    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    results = model(frame)[0]

    seats = []

    for box in results.boxes.data.tolist():

        x1,y1,x2,y2,score,cls = box

        if int(cls) == 56 and score > 0.3:  # chair class

            seats.append((x1,y1,x2,y2))

            cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)

    cv2.imshow("Seat Initialization",frame)

    key = cv2.waitKey(1)

    if key == ord("s"):

        with open("data/seats.json","w") as f:
            json.dump(seats,f)

        print("Seats saved!")
        break

cap.release()
cv2.destroyAllWindows()