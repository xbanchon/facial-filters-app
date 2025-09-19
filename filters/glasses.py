import cv2
import pywavefront
import numpy as np

scene = pywavefront.Wavefront('assets/objects/oculos.obj', collect_faces=True)
vertices = np.array(scene.vertices)  

mesh_indices = [1322, 1053, 471, 1218, 511, 1257, 654, 1386, 216, 1146]
landmark_indices = [8, 168, 33, 263, 65, 295, 127, 356, 119, 348]

focal_length = 1.2 * 640  
center = (640 / 2, 480 / 2)
camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype=np.float64)
dist_coeffs = np.zeros((4, 1)) 

class GlassesFilter:
    def __init__(self, face_mesh):
        self.face_mesh = face_mesh
    
    def apply_filter(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = np.array([(l.x * frame.shape[1], l.y * frame.shape[0]) for l in face_landmarks.landmark])

                image_points = np.array([landmarks[i] for i in landmark_indices], dtype=np.float64)
                model_points = np.array([vertices[i] for i in mesh_indices], dtype=np.float64)

                success, rotation_vector, translation_vector = cv2.solvePnP(
                    model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
                )
                if not success:
                    continue

                projected_points, _ = cv2.projectPoints(vertices, rotation_vector, translation_vector, camera_matrix, dist_coeffs)
                projected_points = projected_points.squeeze().astype(int)

                overlay = frame.copy()
                for mesh in scene.mesh_list:
                    for face in mesh.faces:
                        face_indices = [idx - 1 if max(face) > len(vertices) else idx for idx in face]
                        pts = projected_points[face_indices]
                        pts = pts.reshape((-1, 1, 2))
                        if np.all((pts[:,0,0] >= 0) & (pts[:,0,0] < frame.shape[1]) & (pts[:,0,1] >= 0) & (pts[:,0,1] < frame.shape[0])):
                            cv2.fillPoly(overlay, [pts], color=(0, 0, 0))  

                alpha = 1  
                image = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

                return image