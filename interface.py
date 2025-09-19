import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import mediapipe as mp
import time
import os

from filters.clown import ClownFilter
from filters.glasses import GlassesFilter
from filters.pixel_to_hd import PixelToHDFilter
from filters.expressions import ExpressionSparkleFilter
from filters.cartoon_eyes import CartoonEyesFilter
from filters.starkid import StarkidFilter
from filters.mime import MimeFilter


class Interface:
    def __init__(self, root, cap, face_mesh):
        self.root = root
        self.cap = cap
        self.face_mesh = face_mesh
        self.root.title("Facial Filters Interface")
        self.recording = False
        self.video_writer = None
        self.active_filter = None
        self.current_frame = None

        # Filter instances
        self.clown_filter = ClownFilter(face_mesh=face_mesh)
        self.glasses_filter = GlassesFilter(face_mesh=face_mesh)
        self.pixel_to_hd_filter = PixelToHDFilter(face_mesh=face_mesh)
        self.expr_sparkle_filter = ExpressionSparkleFilter(face_mesh=face_mesh)
        self.cartoon_eyes_filter = CartoonEyesFilter(face_mesh=face_mesh)
        self.starkid_filter = StarkidFilter(face_mesh=face_mesh)
        self.mime_filter = MimeFilter(face_mesh=face_mesh)

        #Main frame setup
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Video display (background)
        self.video_label = tk.Label(self.main_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Controls (right)
        # Load icons
        self.capture_img = Image.open("icons/capture_icon.png")
        self.capture_img = self.capture_img.resize((48, 48), Image.LANCZOS)
        self.capture_icon = ImageTk.PhotoImage(self.capture_img)

        self.record_img = Image.open("icons/record_icon.png")
        self.record_img = self.record_img.resize((48, 48), Image.LANCZOS)
        self.record_icon = ImageTk.PhotoImage(self.record_img)

        self.stop_img = Image.open("icons/stop_icon.png")
        self.stop_img = self.stop_img.resize((48, 48), Image.LANCZOS)
        self.stop_icon = ImageTk.PhotoImage(self.stop_img)

        self.clown_img = Image.open("icons/clown_icon.png")
        self.clown_img = self.clown_img.resize((48, 48), Image.LANCZOS)
        self.clown_icon = ImageTk.PhotoImage(self.clown_img)

        self.glasses_img = Image.open("icons/glasses_icon.png")
        self.glasses_img = self.glasses_img.resize((48, 48), Image.LANCZOS)
        self.glasses_icon = ImageTk.PhotoImage(self.glasses_img)

        self.pixel_face_img = Image.open("icons/pixel_face_icon.png")
        self.pixel_face_img = self.pixel_face_img.resize((48, 48), Image.LANCZOS)
        self.pixel_face_icon = ImageTk.PhotoImage(self.pixel_face_img)

        self.expr_sparkle_img = Image.open("icons/expr_sparkle_icon.png")
        self.expr_sparkle_img = self.expr_sparkle_img.resize((48, 48), Image.LANCZOS)
        self.expr_sparkle_icon = ImageTk.PhotoImage(self.expr_sparkle_img)

        self.cartoon_eyes_img = Image.open("icons/cartoon_eyes_icon.png")
        self.cartoon_eyes_img = self.cartoon_eyes_img.resize((48, 48), Image.LANCZOS)
        self.cartoon_eyes_icon = ImageTk.PhotoImage(self.cartoon_eyes_img)

        self.starkid_img = Image.open("icons/starkid_icon.png")
        self.starkid_img = self.starkid_img.resize((48, 48), Image.LANCZOS)
        self.starkid_icon = ImageTk.PhotoImage(self.starkid_img)

        self.mime_img = Image.open("icons/mime_icon.png")
        self.mime_img = self.mime_img.resize((48, 48), Image.LANCZOS)
        self.mime_icon = ImageTk.PhotoImage(self.mime_img)

        # Create round icon buttons
        self.record_btn = tk.Button(
            self.main_frame, image=self.record_icon, command=self.toggle_record,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.record_btn.place(relx=0.9, rely=0.35, anchor="center")

        self.capture_btn = tk.Button(
            self.main_frame, image=self.capture_icon, command=self.capture_image,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.capture_btn.place(relx=0.9, rely=0.65, anchor="center")

        # Filter buttons
        self.filter1_btn = tk.Button(
            self.main_frame, image=self.clown_icon, command=self.apply_clown_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.filter1_btn.place(relx=0.05, rely=0.9, anchor="center")

        self.filter2_btn = tk.Button(
            self.main_frame, image=self.glasses_icon, command=self.apply_glasses_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.filter2_btn.place(relx=0.2, rely=0.9, anchor="center")

        self.filter3_btn = tk.Button(
            self.main_frame, image=self.pixel_face_icon, command=self.apply_pixel_to_hd_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.filter3_btn.place(relx=0.35, rely=0.9, anchor="center")

        self.filter4_btn = tk.Button(
            self.main_frame, image=self.expr_sparkle_icon, command=self.apply_expr_sparkle_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.filter4_btn.place(relx=0.5, rely=0.9, anchor="center")

        self.filter5_btn = tk.Button(
            self.main_frame, image=self.cartoon_eyes_icon, command=self.apply_cartoon_eyes_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.filter5_btn.place(relx=0.65, rely=0.9, anchor="center")   

        self.filter6_btn = tk.Button(
            self.main_frame, image=self.starkid_icon, command=self.apply_starkid_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )     
        self.filter6_btn.place(relx=0.8, rely=0.9, anchor="center")

        self.filter7_btn = tk.Button(
            self.main_frame, image=self.mime_icon, command=self.apply_mime_filter,
            borderwidth=0, highlightthickness=0, bg="white", activebackground="white"
        )
        self.filter7_btn.place(relx=0.95, rely=0.9, anchor="center")

        self.update_video()

    def update_video(self):
        ret, frame = self.cap.read()
        if ret:
            if self.active_filter == "clown":
                try:
                    filtered_frame = self.clown_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Clown filter error: {e}")

            elif self.active_filter == "glasses":
                try:
                    filtered_frame = self.glasses_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Glasses filter error: {e}")
            
            elif self.active_filter == "pixel_to_hd":
                try:
                    filtered_frame = self.pixel_to_hd_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Pixel to HD filter error: {e}")
            
            elif self.active_filter == "expr_sparkle":
                try:
                    filtered_frame = self.expr_sparkle_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Expression sparkle filter error: {e}")
            
            elif self.active_filter == "cartoon_eyes":
                try:
                    filtered_frame = self.cartoon_eyes_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Cartoon eyes filter error: {e}")
            
            elif self.active_filter == "starkid":
                try:
                    filtered_frame = self.starkid_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Starkid filter error: {e}")

            elif self.active_filter == "mime":
                try:
                    filtered_frame = self.mime_filter.apply_filter(frame)
                    if filtered_frame is not None:
                        frame = filtered_frame
                except Exception as e:
                    print(f"Mime filter error: {e}")
            

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            self.current_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_BGR2RGB)  
            if self.recording and self.video_writer is not None:
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                self.video_writer.write(bgr_frame)
        self.root.after(10, self.update_video)

    def toggle_record(self):
        self.recording = not self.recording
        if self.recording:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            fps = 20.0
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            filename = f"{time.strftime('%Y-%m-%d_%H%M%S', time.localtime(time.time()))}.avi"
            filepath = os.path.join(os.path.expanduser("~"), f"Videos/Filter Recordings/{filename}") #Saves in user's Videos folder
            self.video_writer = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
            self.record_btn.config(image=self.stop_icon)
            print("Recording started.")
        else:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self.record_btn.config(text="Record")
            print("Recording stopped.")

    def capture_image(self):
        if self.current_frame is None:
            print("No frame to capture.")
            return
        filename = f"{time.strftime('%Y-%m-%d_%H%M%S', time.localtime(time.time()))}.png"
        filepath = os.path.join(os.path.expanduser("~"), f"Pictures/Filter Captures/{filename}") #Saves in user's Pictures folder
        try:
            cv2.imwrite(filepath, self.current_frame)
        except Exception as e:
            print(f"Error saving image: {e}")
            return
        print("Image captured!")

    def apply_clown_filter(self):
        if self.active_filter == "clown":
            self.active_filter = None
            print("Clown filter deactivated.")
        else:
            self.active_filter = "clown"
            print("Clown filter activated.")

    def apply_glasses_filter(self):
        if self.active_filter == "glasses":
            self.active_filter = None
            print("Glasses filter deactivated.")
        else:
            self.active_filter = "glasses"
            print("Glasses filter activated.")

    def apply_pixel_to_hd_filter(self):
        if self.active_filter == "pixel_to_hd":
            self.active_filter = None
            print("Pixel to HD filter deactivated.")
        else:
            self.active_filter = "pixel_to_hd"
            print("Pixel to HD filter activated.")

    def apply_expr_sparkle_filter(self):
        if self.active_filter == "expr_sparkle":
            self.active_filter = None
            print("Expression sparkle filter deactivated.")
        else:
            self.active_filter = "expr_sparkle"
            print("Expression sparkle filter activated.")

    def apply_cartoon_eyes_filter(self):
        if self.active_filter == "cartoon_eyes":
            self.active_filter = None
            print("Cartoon eyes filter deactivated.")
        else:
            self.active_filter = "cartoon_eyes"
            print("Cartoon eyes filter activated.")
    
    def apply_starkid_filter(self):
        if self.active_filter == "starkid":
            self.active_filter = None
            print("Starkid filter deactivated.")
        else:
            self.active_filter = "starkid"
            print("Starkid filter activated.")
    
    def apply_mime_filter(self):
        if self.active_filter == "mime":
            self.active_filter = None
            print("Mime filter deactivated.")
        else:
            self.active_filter = "mime"
            print("Mime filter activated.")

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()
            cv2.destroyAllWindows()  

if __name__ == "__main__":
    root = tk.Tk()
    cap = cv2.VideoCapture(0)  
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()

    app = Interface(root, cap, face_mesh)
    root.mainloop()
