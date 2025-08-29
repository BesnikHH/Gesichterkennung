import cv2
import matplotlib.pyplot as plt
import numpy as np

# Pfad auf zu untersuchenden Bild setzen
img = cv2.imread("a.PNG")

cv2.imshow("Original", img)
cv2.waitKey(0)  # wartet, bis eine Taste gedrückt wird
cv2.destroyAllWindows()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("Gray", gray)
cv2.waitKey(0)

# Pfad zur eigenen XML-Datei anpassen
gesichtErkennung = cv2.CascadeClassifier("/opt/anaconda3/lib/python3.12/site-packages/cv2/data/haarcascade_frontalface_alt.xml")
faces = gesichtErkennung.detectMultiScale(gray, minNeighbors=15)

c = img.copy()
for face in faces:
    
    x, y, w, h = face
    cv2.rectangle(c, (x, y), (x+w, y+h), (255, 0, 0), 10)

cv2.imshow("", c)
cv2.waitKey(0)
cv2.destroyAllWindows()