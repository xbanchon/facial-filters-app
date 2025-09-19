import cv2
import numpy as np

LIPS_OUTER_CONTOUR = [61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 291]
LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW_INDICES = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
FACE_CONTOUR_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

class MimeFilter:
    def __init__(self, face_mesh):
        self.face_mesh = face_mesh
    
    def draw_filter(self, frame, face_landmarks):
            h, w, _ = frame.shape
            landmarks = face_landmarks.landmark
            original_image = frame.copy()
            
            # Crear polígono para rellenar la cara completa
            face_points = []
            for idx in FACE_CONTOUR_INDICES:
                landmark = landmarks[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                face_points.append([x, y])
            
            # Convertir a array de numpy y rellenar polígono de la cara
            face_array = np.array(face_points, dtype=np.int32)
            cv2.fillPoly(frame, [face_array], (255, 255, 255))
            
            # Crear polígono para rellenar solo los labios (contorno exterior)
            lip_points = []
            for idx in LIPS_OUTER_CONTOUR:
                landmark = landmarks[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                lip_points.append([x, y])
            
            # Convertir a array de numpy y rellenar polígono
            lip_array = np.array(lip_points, dtype=np.int32)
            cv2.fillPoly(frame, [lip_array], (0, 0, 255))

            # Crear polígonos para rellenar cejas
            # Ceja izquierda
            left_eyebrow_points = []
            for idx in LEFT_EYEBROW_INDICES:
                landmark = landmarks[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                left_eyebrow_points.append([x, y])
            
            left_eyebrow_array = np.array(left_eyebrow_points, dtype=np.int32)
            cv2.fillPoly(frame, [left_eyebrow_array], (0, 0, 0))
            
            # Ceja derecha
            right_eyebrow_points = []
            for idx in RIGHT_EYEBROW_INDICES:
                landmark = landmarks[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                right_eyebrow_points.append([x, y])
            
            right_eyebrow_array = np.array(right_eyebrow_points, dtype=np.int32)
            cv2.fillPoly(frame, [right_eyebrow_array], (0, 0, 0))
            
            # Restaurar los ojos de la imagen original
            # Ojo izquierdo
            left_eye_points = []
            for idx in LEFT_EYE_INDICES:
                landmark = landmarks[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                left_eye_points.append([x, y])
            
            left_eye_array = np.array(left_eye_points, dtype=np.int32)
            eye_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(eye_mask, [left_eye_array], 255)
            frame[eye_mask == 255] = original_image[eye_mask == 255]
            
            # Ojo derecho
            right_eye_points = []
            for idx in RIGHT_EYE_INDICES:
                landmark = landmarks[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                right_eye_points.append([x, y])
            
            right_eye_array = np.array(right_eye_points, dtype=np.int32)
            eye_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(eye_mask, [right_eye_array], 255)
            frame[eye_mask == 255] = original_image[eye_mask == 255]
            
            return frame

    def apply_filter(self, frame):
        # Convertir a RGB
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Procesar la imagen
        results = self.face_mesh.process(rgb_image)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                image = self.draw_filter(frame, face_landmarks)
        
        # Mostrar imagen
        return image