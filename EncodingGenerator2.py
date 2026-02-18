import cv2
import os
import pickle
import face_recognition

# importing student images
folderPath = 'Images'
pathList = os.listdir(folderPath)
print(pathList)

imgList = []
studentIds = []

for path in pathList:
    imgList.append(cv2.imread(os.path.join(folderPath, path)))
    studentIds.append(os.path.splitext(path)[0])

print("Student IDs:", studentIds)


def findEncodings(imageList):
    encodeList = []
    for img in imageList:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        faces = face_recognition.face_encodings(img)

        if len(faces) > 0:
            encodeList.append(faces[0])
        else:
            print("⚠ No face found!")
            encodeList.append(None)

    return encodeList


print("Encoding Started...")
encodeListKnown = findEncodings(imgList)
encodeListKnownWithIds = [encodeListKnown, studentIds]
print("Encoding Complete!")

print(encodeListKnown)

with open("EncodeFile.p", "wb") as file:
    pickle.dump(encodeListKnownWithIds, file)

print("Encoding File Saved!")
