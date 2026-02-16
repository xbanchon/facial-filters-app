import cv2 
import mediapipe as mp
import numpy as np

# Initialize video capture
cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Get 2D landmark points
            landmarks = np.array([(l.x * frame.shape[1], l.y * frame.shape[0]) for l in face_landmarks.landmark])

            # Draw MediaPipe landmarks with indices for mapping help
            for idx, (x, y) in enumerate(landmarks.astype(int)):
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                cv2.putText(frame, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

    cv2.imshow('Frame', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()