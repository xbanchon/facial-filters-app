import cv2
import pywavefront
import numpy as np
import mediapipe as mp

scene = pywavefront.Wavefront('assets/objects/oculos.obj', collect_faces=True)
vertices = np.array(scene.vertices)

# Manual mapping: glasses mesh vertices → facial landmark indices
mesh_indices = [1322, 1053, 471, 1218, 511, 1257, 654, 1386, 216, 1146]
landmark_indices = [8, 168, 33, 263, 65, 295, 127, 356, 119, 348]

# Camera parameters
focal_length = 1.2 * 640
center = (640 / 2, 480 / 2)
camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype=np.float64)
dist_coeffs = np.zeros((4, 1))

class GlassesFilter:
    def __init__(self, face_mesh, debug=False):
        self.face_mesh = face_mesh
        self.debug = debug
    
    def apply_filter(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        # Create separate images for normal view and debug view
        normal_view = frame.copy()
        debug_view = frame.copy()
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = np.array([(l.x * frame.shape[1], l.y * frame.shape[0]) for l in face_landmarks.landmark])

                # Scaling based on face width
                left_eye_outer = landmarks[33]
                right_eye_outer = landmarks[263]
                face_width_px = np.linalg.norm(left_eye_outer - right_eye_outer)

                model_left_eye = vertices[mesh_indices[2]]
                model_right_eye = vertices[mesh_indices[3]]
                model_width = np.linalg.norm(model_left_eye - model_right_eye)

                scale_factor = face_width_px / model_width * 0.9
                model_center = vertices.mean(axis=0)
                scaled_vertices = (vertices - model_center) * scale_factor + model_center

                # Pose estimation
                image_points = np.array([landmarks[i] for i in landmark_indices], dtype=np.float64)
                model_points = np.array([scaled_vertices[i] for i in mesh_indices], dtype=np.float64)

                success, rotation_vector, translation_vector = cv2.solvePnP(
                    model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
                )
                if not success:
                    continue

                projected_points, _ = cv2.projectPoints(scaled_vertices, rotation_vector, translation_vector, camera_matrix, dist_coeffs)
                projected_points = projected_points.squeeze().astype(int)

                # --- NORMAL VIEW RENDER ---
                overlay = normal_view.copy()
                for mesh in scene.mesh_list:
                    for face in mesh.faces:
                        face_indices = [idx - 1 if max(face) > len(vertices) else idx for idx in face]
                        pts = projected_points[face_indices].reshape((-1, 1, 2))
                        if np.all((pts[:, 0, 0] >= 0) & (pts[:, 0, 0] < frame.shape[1]) &
                                  (pts[:, 0, 1] >= 0) & (pts[:, 0, 1] < frame.shape[0])):
                            cv2.fillPoly(overlay, [pts], color=(0, 0, 0))
                alpha = 0.85
                normal_view = cv2.addWeighted(overlay, alpha, normal_view, 1 - alpha, 0)

                # --- DEBUG VIEW RENDER ---
                # Draw all facial landmarks (green)
                for idx, pt in enumerate(landmarks):
                    cv2.circle(debug_view, tuple(pt.astype(int)), 2, (0, 255, 0), -1)
                    if idx in landmark_indices:
                        cv2.putText(debug_view, f"L{idx}", tuple(pt.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                # Draw mapped mesh vertices (red)
                for mesh_idx in mesh_indices:
                    mesh_pt = projected_points[mesh_idx]
                    cv2.circle(debug_view, tuple(mesh_pt), 3, (0, 0, 255), -1)
                    cv2.putText(debug_view, f"M{mesh_idx}", tuple(mesh_pt), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Return combined side-by-side view if debugging
        if self.debug:
            return np.hstack((normal_view, debug_view))
        else:
            return normal_view

cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
glasses_filter = GlassesFilter(face_mesh, debug=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = glasses_filter.apply_filter(frame)

    cv2.imshow('Glasses Filter', frame)
    if cv2.waitKey(1) == 27:
        break