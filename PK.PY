import cv2
import os
import pickle
import face_recognition
import numpy as np
import cvzone
import mysql.connector
from datetime import datetime

# ------------------- DB CONNECTION -------------------
mydb = mysql.connector.connect(
    host="localhost",
    user="root",
    password="poonam@#123$&",
    database="attendance"
)
cursor = mydb.cursor()


# ---------- CHECK IF ATTENDANCE ALREADY MARKED TODAY ----------
def isAttendanceMarkedToday(student_id):
    today = datetime.now().date()
    sql = "SELECT * FROM attendance_records WHERE student_id=%s AND date=%s"
    cursor.execute(sql, (student_id, today))
    result = cursor.fetchone()
    return result is not None


# ---------- SAVE ATTENDANCE IN DATABASE ----------
def markAttendanceDB(student_id, face_crop):

    if isAttendanceMarkedToday(student_id):
        print(f"Already marked today: {student_id}")
        return False

    current_date = datetime.now().date()
    current_time = datetime.now().strftime("%H:%M:%S")

    # Encode image to store in DB
    _, buffer = cv2.imencode('.jpg', face_crop)
    photo_data = buffer.tobytes()

    status = "Present"   # You can set your own logic

    sql = """INSERT INTO attendance_records(student_id, date, time, photo, status)
             VALUES (%s, %s, %s, %s, %s)"""

    values = (student_id, current_date, current_time, photo_data, status)

    cursor.execute(sql, values)
    mydb.commit()

    print(f"Attendance Saved for: {student_id}")
    return True


# ------------------- CAMERA + FACE SYSTEM -------------------
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

chk = True

# Load Background
imgBackground = cv2.imread("attendance systemimage2.jpg")
if imgBackground is None:
    print("Error: Background image not found!")
    exit()

# Webcam frame box
x1, y1 = 124, 293
x2, y2 = 752, 732
frame_width = x2 - x1
frame_height = y2 - y1

# Load Encodings
with open('EncodeFile.p', 'rb') as file:
    encodeListKnown, studentIds = pickle.load(file)

print("Loaded Encodings:", studentIds)

while True:

    success, img = cap.read()
    if not success:
        print("Camera error!")
        break

    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmallRGB = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    faceCurFrame = face_recognition.face_locations(imgSmallRGB)
    encodeCurFrame = face_recognition.face_encodings(imgSmallRGB, faceCurFrame)

    bg = imgBackground.copy()

    imgResized = cv2.resize(img, (frame_width, frame_height))
    bg[y1:y2, x1:x2] = imgResized

    for encodeFace, faceLoc in zip(encodeCurFrame, faceCurFrame):

        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        if len(faceDis) == 0:
            continue

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = studentIds[matchIndex]

            top, right, bottom, left = faceLoc
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Crop face to save in DB
            face_crop = img[top:bottom, left:right]

            if chk:

                if markAttendanceDB(name, face_crop):
                    cv2.putText(bg, f"Detected: {name}", (100, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                else:
                    cv2.putText(bg, f"Already Marked Today", (100, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

                
            bbox = (55 + left, 162 + top, right - left, bottom - top)
            bg = cvzone.cornerRect(bg, bbox, rt=0)

    cv2.rectangle(bg, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(bg, "Welcome!", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Attendance System", bg)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
