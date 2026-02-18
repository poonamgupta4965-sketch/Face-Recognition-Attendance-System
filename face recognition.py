import cv2

img = cv2.imread("attendance systemimage2.jpg")
print(img.shape)

cv2.imshow("Template", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
