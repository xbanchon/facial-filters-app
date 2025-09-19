import cv2
import numpy as np

# Definir colores (BGR)
ROJO = (0, 0, 255)      # Nariz
BLANCO = (255, 255, 255) # Cara
AZUL = (255, 0, 0)      # Sombrero
AMARILLO = (0, 255, 255) # Pelo
NEGRO = (0, 0, 0)       # Ojos, boca
ROSA = (203, 192, 255)  # Mejillas

class ClownFilter:
    def __init__(self, face_mesh):
        self.face_mesh = face_mesh
    
    def draw_filter(self, frame, face_landmarks):
        h, w, _ = frame.shape
        landmarks = face_landmarks.landmark
        
        # Crear una capa transparente para dibujar el payaso
        overlay = frame.copy()
        
        # 1. Cara blanca (usar contorno facial)
        cara_puntos = []
        for idx in [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 
                    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            cara_puntos.append([x, y])
        
        # Crear polígono relleno para la cara
        cv2.fillPoly(overlay, [np.array(cara_puntos, dtype=np.int32)], BLANCO)
        
        # 2. Ojos negros
        # Ojo izquierdo
        ojo_izq_puntos = []
        for idx in [33, 246, 161, 160, 159, 158, 157, 173]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            ojo_izq_puntos.append([x, y])
        cv2.fillPoly(overlay, [np.array(ojo_izq_puntos, dtype=np.int32)], NEGRO)
        
        # Ojo derecho
        ojo_der_puntos = []
        for idx in [263, 466, 388, 387, 386, 385, 384, 398]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            ojo_der_puntos.append([x, y])
        cv2.fillPoly(overlay, [np.array(ojo_der_puntos, dtype=np.int32)], NEGRO)
        
        # 3. Nariz roja
        nariz_puntos = []
        for idx in [4, 45, 51, 134, 131, 102, 64, 49]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            nariz_puntos.append([x, y])
        cv2.fillPoly(overlay, [np.array(nariz_puntos, dtype=np.int32)], ROJO)
        
        # 4. Boca negra (sonrisa de payaso)
        boca_puntos = []
        for idx in [61, 185, 40, 39, 37, 267, 269, 270, 409, 291, 
                    375, 321, 405, 314, 17, 84, 181, 91]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            boca_puntos.append([x, y])
        cv2.fillPoly(overlay, [np.array(boca_puntos, dtype=np.int32)], NEGRO)
        
        # 5. Mejillas rosadas
        mejilla_izq_puntos = []
        for idx in [116, 111, 117, 118, 119, 100, 47, 126]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            mejilla_izq_puntos.append([x, y])
        cv2.fillPoly(overlay, [np.array(mejilla_izq_puntos, dtype=np.int32)], ROSA)
        
        mejilla_der_puntos = []
        for idx in [345, 340, 346, 347, 348, 329, 277, 355]:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            mejilla_der_puntos.append([x, y])
        cv2.fillPoly(overlay, [np.array(mejilla_der_puntos, dtype=np.int32)], ROSA)
        
        # 6. Sombrero de payaso (parte superior)
        frente_y = int(landmarks[10].y * h)
        cabeza_x = int(landmarks[10].x * w)
        cabeza_y = int(landmarks[10].y * h - 100)
        
        sombrero_puntos = np.array([
            [cabeza_x - 100, frente_y - 30],
            [cabeza_x - 50, cabeza_y],
            [cabeza_x, cabeza_y - 20],
            [cabeza_x + 50, cabeza_y],
            [cabeza_x + 100, frente_y - 30]
        ], dtype=np.int32)
        cv2.fillPoly(overlay, [sombrero_puntos], AZUL)
        
        # 7. Pelo de payaso (bolas de colores)
        colores_pelo = [ROJO, AMARILLO, AZUL, ROJO, AMARILLO]
        posiciones_pelo = [
            (cabeza_x - 80, frente_y - 50),
            (cabeza_x - 40, frente_y - 80),
            (cabeza_x, frente_y - 90),
            (cabeza_x + 40, frente_y - 80),
            (cabeza_x + 80, frente_y - 50)
        ]
        
        for color, (x, y) in zip(colores_pelo, posiciones_pelo):
            cv2.circle(overlay, (x, y), 30, color, -1)
        
        # Combinar la capa de payaso con la imagen original
        alpha = 0.7  # Transparencia
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        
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
