import cv2

import os
import pickle
import face_recognition


#importing student images
folderPath='Images'
pathList=os.listdir(folderPath)
print(pathList)
imgList=[]
studentIds=[]
for path in pathList:
    imgList.append(cv2.imread(os.path.join(folderPath,path)))
    studentIds.append(os.path.splitext(path)[0])
     
    print("studentIds")

    def findEncodings(ImageList):
        encodeList=[]
        for img in imgList:
            img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            face_recognition.face_encodings(img)[0]
            encode=face_recognition.face_encodings(img)
            encodeList.append(encode)
        return encodeList
print("Encoding Started...") 
encodeListKnown=findEncodings(imgList)
encodeListKnownWithIds=[encodeListKnown,studentIds]
print(encodeListKnown)
print("Encoding Complete")
file=open("EncodeFile.p",'wb')
pickle.dump(encodeListKnownWithIds,file)
file.close()
        
        
        
 
    

    
     