import cv2
from transformers import pipeline
from PIL import Image

custom_pipeline = pipeline(
    'image-classification', 
    model='trpakov/vit-face-expression')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame")
        continue

    cv2.imshow('frame', frame)
    frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = custom_pipeline(frame)
    print(res)
    if cv2.waitKey(1) == ord('q'):
        break
        
cap.release()
cv2.destroyAllWindows()