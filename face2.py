import cv2
import os
import pickle
import face_recognition
import numpy as np
import cvzone

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
chk=True
# Load background template
imgBackground = cv2.imread("attendance systemimage2.jpg")
if imgBackground is None:
    print("Error: Background image not found!")
    exit()

# Webcam frame box position
x1, y1 = 124, 293
x2, y2 = 752, 732

frame_width = x2 - x1
frame_height = y2 - y1

# Load encoding file
with open('EncodeFile.p', 'rb') as file:
    encodeListKnown, studentIds = pickle.load(file)

print("Loaded Encodings:", studentIds)

while True:
        success, img = cap.read()
        if not success:
            print("Camera error!")
            break

        # SMALL SIZE for fast recognition
        imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        imgSmallRGB = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

        # Detect faces
        faceCurFrame = face_recognition.face_locations(imgSmallRGB)
        encodeCurFrame = face_recognition.face_encodings(imgSmallRGB, faceCurFrame)

        bg = imgBackground.copy()

        # Paste webcam frame
        imgResized = cv2.resize(img, (frame_width, frame_height))
        bg[y1:y2, x1:x2] = imgResized

        # Loop through detected faces
        for encodeFace, faceLoc in zip(encodeCurFrame, faceCurFrame):
            if chk:
   
                matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                if len(faceDis)==0:
                    continue
                matchIndex = np.argmin(faceDis)
                if matchIndex<0 or matchIndex >=len(matches):
                    continue
                if matches[matchIndex]:
                   
                    name = studentIds[matchIndex]
                    if chk:
        
                     cv2.putText(bg, f"Detected: {name}", (100, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    chk=False
                else:
                    cv2.putText(bg,"Already Marked!",(100,100),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,255),3)
            
                
                top,right,bottom,left=faceLoc
                #scale back to original size
                top,right,bottom,left=  top * 4, right * 4, bottom * 4, left *4

                # Draw box on template (not webcam window)
                bbox = (55 + left, 162 + top, right - left, bottom - top)
                bg = cvzone.cornerRect(bg, bbox, rt=0)



        # Draw decorative graphics
        cv2.rectangle(bg, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(bg, "Welcome!", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        center_x = x1 + frame_width // 2
        center_y = y1 + frame_height // 2
        cv2.circle(bg, (center_x, center_y), 30, (255, 0, 0), 4)

        # Show UI
        cv2.imshow("Attendance System", bg)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        else:
         cv2.putText(bg, "Already marked", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cap.release()
cv2.destroyAllWindows()

