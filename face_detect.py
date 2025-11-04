import cv2 as cv
import numpy as np
#read image
img=cv.imread('photos/peoplee.jpeg')

face_cascade=cv.CascadeClassifier('haar_face.xml')

gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
faces=face_cascade.detectMultiScale(gray,1.1,1)
for (x,y,w,h) in faces:
    cv.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
print(f'faces found : {len(faces)}')
cv.imshow('Detected Face',img)
cv.waitKey(0)
