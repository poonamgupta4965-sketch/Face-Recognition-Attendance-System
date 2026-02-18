import cv2
import os
import pickle
import numpy as np
import face_recognition
import cvzone
face_cascade=cv2.CascadeClassifier("haarcascade_frontalface_default (1).xml")

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Load template
imgBackground = cv2.imread("attendance systemimage2.jpg")
if imgBackground is None:
    print("Error: Background image not found!")
    exit()

# Left frame coordinates
x1, y1 = 124, 293
x2, y2 = 752, 732

frame_width = x2 - x1
frame_height = y2 - y1
#load the encoding file
# load the encoding file
# load the encoding file
with open('EncodeFile.p', 'rb') as file:
    encodeListKnownWithIds = pickle.load(file)
encodeListKnown, studentIds = encodeListKnownWithIds
file.close()
#print(studentIds)
while True:
    success, img = cap.read()
    imgs=cv2.resize(img,(0,0),None,0.25,0.25)
    imgs=cv2.cvtColor(imgs,cv2.COLOR_BGR2RGB)
    faceCurFrame=face_recognition.face_locations(imgs)
    encodeCurFrame=face_recognition.face_encodings(imgs,faceCurFrame)
                   
    if not success:
        print("Camera error!")
        break

    imgResized = cv2.resize(img, (frame_width, frame_height))

    for encodeFace,faceLoc in zip(encodeCurFrame,faceCurFrame):
        matches=face_recognition.compare_faces(encodeListKnown,encodeFace)
        faceDis=face_recognition.face_distance(encodeListKnown,encodeFace)
        #print("matches",matches)
        #print("faceDis",faceDis)

        matchIndex=np.argmin(faceDis)
        #print("matchIndex",matchIndex)

        if matches[matchIndex]:
            #print("known Face Detected")
            #print(studentIds[matchIndex)

            top,right,bottom,left=faceLoc
            top,right,bottom,left=  top *4, right*4, bottom *4, left*4

            bbox= 55+left, 162+right, x2-x1, y2-y1
            imgBackground=cvzone.cornerRect(imgBackground,bbox,rt=0)

 
 
    # Copy the background
    bg = imgBackground.copy()

    # Paste webcam feed
    bg[y1:y2, x1:x2] = imgResized

    # --- Add graphics here ---

    # Draw rectangle around webcam feed
    cv2.rectangle(bg, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Green rectangle, thickness 3

    # Add some text above the webcam feed
    cv2.putText(bg, "Welcome, Poonam!", (x1, y1-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Draw a circle at the center of the webcam feed
    center_x = x1 + frame_width // 2
    center_y = y1 + frame_height // 2
    cv2.circle(bg, (center_x, center_y), 30, (255, 0, 0), 4)  # Blue circle

    cv2.imshow("Attendance System", bg)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
