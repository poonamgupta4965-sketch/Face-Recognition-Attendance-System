import cv2
import os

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

while True:
    success, img = cap.read()
    if not success:
        print("Camera error!")
        break

    imgResized = cv2.resize(img, (frame_width, frame_height))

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
