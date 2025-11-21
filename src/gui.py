import os
import time
import threading
from datetime import datetime
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import pygame

from detector import DrowsinessDetector

# ---------- Configuration ----------
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")

# ---------- GUI App ----------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


class VigilantEye(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Vigilant Eye — Stay Awake, Stay Safe")
        self.geometry("1250x780")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # detector & state
        self.detector = DrowsinessDetector()
        self.cap = None
        self.camera_thread = None
        self.processing_thread = None
        self.running = False
        self.current_image = None

        # Thread-safe frame handling
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.new_frame_available = threading.Event()

        # alarm + audio (safe init)
        try:
            pygame.mixer.init()
        except Exception:
            pass
        self.available_alarms = self._scan_alarms()
        self.selected_alarm = self.available_alarms[0] if self.available_alarms else None
        self.alarm_sound = None
        if self.selected_alarm:
            try:
                self.alarm_sound = pygame.mixer.Sound(self.selected_alarm)
            except Exception:
                self.alarm_sound = None
        self.alarm_channel = pygame.mixer.Channel(0) if pygame.mixer.get_init() else None
        self.alarm_volume = 0.7
        if self.alarm_sound:
            try:
                self.alarm_sound.set_volume(self.alarm_volume)
            except Exception:
                pass

        # statistics
        self.fatigue_history = []
        self.session_start = None
        self.eye_closed_start_time = None
        self.head_tilt_start_time = None
        self.alarm_active = False
        self.current_alert_level = "NORMAL"

        # ---------- Medical-Grade Thresholds ----------
        self.EAR_THRESHOLD = 0.25
        self.MICROSLEEP_THRESHOLD = 3.0
        self.DROWSINESS_THRESHOLD = 5.0
        self.EMERGENCY_THRESHOLD = 10.0
        self.HEAD_TILT_THRESHOLD = 3.0
        self.FATIGUE_THRESHOLD = 60
        self.FPS = 15  # Reduced for stability

        # overlay toggle
        self.show_overlays = True

        # build UI with improved layout
        self._create_main_layout()

    def _create_main_layout(self):
        """Create the main layout with better spacing"""
        main_container = ctk.CTkFrame(self)
        main_container.pack(fill="both", expand=True, padx=8, pady=8)
        self._build_left_panel(main_container)
        self._build_right_panel(main_container)

    def _build_left_panel(self, parent):
        left = ctk.CTkFrame(parent, width=750)
        left.pack(side="left", fill="both", expand=True, padx=(0, 4), pady=0)

        cam_frame = ctk.CTkFrame(left)
        cam_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self.video_label = ctk.CTkLabel(cam_frame, text="Camera Feed\n\nClick 'Start Monitoring' to begin", 
                                      anchor="center", font=ctk.CTkFont(size=14))
        self.video_label.pack(fill="both", expand=True, padx=2, pady=2)

        controls = ctk.CTkFrame(left, height=70)
        controls.pack(fill="x", padx=4, pady=4)

        btn_frame = ctk.CTkFrame(controls)
        btn_frame.pack(fill="x", padx=4, pady=2)

        self.start_btn = ctk.CTkButton(btn_frame, text="Start Monitoring", command=self.start_session, 
                                     width=140, fg_color="#2E8B57", hover_color="#3CB371")
        self.start_btn.pack(side="left", padx=2, pady=2)

        self.stop_btn = ctk.CTkButton(btn_frame, text="Stop Monitoring", command=self.stop_session, 
                                    width=140, fg_color="#B22222", hover_color="#DC143C")
        self.stop_btn.pack(side="left", padx=2, pady=2)

        self.overlay_btn = ctk.CTkButton(btn_frame, text="Hide Overlays", command=self._toggle_overlay, width=140)
        self.overlay_btn.pack(side="left", padx=2, pady=2)

        audio_frame = ctk.CTkFrame(controls)
        audio_frame.pack(fill="x", padx=4, pady=2)

        ctk.CTkLabel(audio_frame, text="Alert Sound:").pack(side="left", padx=2)
        self.alarm_combo = ctk.CTkComboBox(audio_frame, values=self.available_alarms, command=self.on_alarm_change, width=180)
        self.alarm_combo.set(self.selected_alarm or "")
        self.alarm_combo.pack(side="left", padx=2)

        ctk.CTkLabel(audio_frame, text="Volume:").pack(side="left", padx=(10,2))
        self.vol_slider = ctk.CTkSlider(audio_frame, from_=0.0, to=1.0, number_of_steps=10, command=self.set_volume, width=80)
        self.vol_slider.set(self.alarm_volume)
        self.vol_slider.pack(side="left", padx=2)

        status_frame = ctk.CTkFrame(left, height=30)
        status_frame.pack(fill="x", padx=4, pady=2)
        self.status_label = ctk.CTkLabel(status_frame, text="Status: Ready to start monitoring")
        self.status_label.pack(side="left", padx=8, pady=4)

    def _build_right_panel(self, parent):
        right = ctk.CTkFrame(parent, width=400)  
        right.pack(side="right", fill="y", padx=(4, 0), pady=0)
        right.pack_propagate(False)

        # Header - more compact
        header_frame = ctk.CTkFrame(right, fg_color="transparent", height=40)
        header_frame.pack(fill="x", padx=6, pady=4)
        header_frame.pack_propagate(False)
        
        ctk.CTkLabel(header_frame, text="VIGILANT EYE", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(2,0))
        ctk.CTkLabel(header_frame, text="Stay Awake, Stay Safe", 
                    font=ctk.CTkFont(size=10), text_color="lightblue").pack()

        # Alert Status Section - more compact
        alert_frame = ctk.CTkFrame(right, height=90)
        alert_frame.pack(fill="x", padx=6, pady=3)
        alert_frame.pack_propagate(False)

        ctk.CTkLabel(alert_frame, text="ALERT STATUS", 
                    font=ctk.CTkFont(weight="bold", size=12)).pack(anchor="w", pady=(6,2), padx=8)

        self.lbl_alert = ctk.CTkLabel(alert_frame, text="ALL CLEAR", 
                                    text_color="green", font=ctk.CTkFont(weight="bold", size=14))
        self.lbl_alert.pack(anchor="w", pady=1, padx=8)

        status_grid = ctk.CTkFrame(alert_frame, fg_color="transparent")
        status_grid.pack(fill="x", padx=8, pady=2)
        
        self.lbl_eye_closed = ctk.CTkLabel(status_grid, text="Eyes: 0.0s", font=ctk.CTkFont(size=11))
        self.lbl_eye_closed.pack(side="left")
        
        self.lbl_head_tilt = ctk.CTkLabel(status_grid, text="Head: 0.0s", font=ctk.CTkFont(size=11))
        self.lbl_head_tilt.pack(side="right")

        # Metrics Section - more compact
        metrics_frame = ctk.CTkFrame(right, height=90)
        metrics_frame.pack(fill="x", padx=6, pady=3)
        metrics_frame.pack_propagate(False)

        ctk.CTkLabel(metrics_frame, text="REAL-TIME METRICS", 
                    font=ctk.CTkFont(weight="bold", size=12)).pack(anchor="w", pady=(6,2), padx=8)

        metrics_grid = ctk.CTkFrame(metrics_frame, fg_color="transparent")
        metrics_grid.pack(fill="both", expand=True, padx=8, pady=2)

        # Row 1
        row1 = ctk.CTkFrame(metrics_grid, fg_color="transparent", height=20)
        row1.pack(fill="x", pady=1)
        self.lbl_fatigue = ctk.CTkLabel(row1, text="Fatigue: 0.00%", font=ctk.CTkFont(size=12), anchor="w")
        self.lbl_fatigue.pack(side="left", fill="x", expand=True)
        self.lbl_ear = ctk.CTkLabel(row1, text="EAR: 0.000", font=ctk.CTkFont(size=12), anchor="w")
        self.lbl_ear.pack(side="right", fill="x", expand=True)

        # Row 2
        row2 = ctk.CTkFrame(metrics_grid, fg_color="transparent", height=20)
        row2.pack(fill="x", pady=1)
        self.lbl_mar = ctk.CTkLabel(row2, text="MAR: 0.000", font=ctk.CTkFont(size=12), anchor="w")
        self.lbl_mar.pack(side="left", fill="x", expand=True)
        self.lbl_head = ctk.CTkLabel(row2, text="Head: Normal", font=ctk.CTkFont(size=12), anchor="w")
        self.lbl_head.pack(side="right", fill="x", expand=True)

        # Fatigue Chart - smaller
        chart_frame = ctk.CTkFrame(right, height=195)
        chart_frame.pack(fill="x", padx=6, pady=3)
        chart_frame.pack_propagate(False)
        
        ctk.CTkLabel(chart_frame, text="FATIGUE TREND", 
                    font=ctk.CTkFont(weight="bold", size=11)).pack(anchor="w", pady=(6,2), padx=8)
        
        self.fig, self.ax = plt.subplots(figsize=(4, 1.8))  # Smaller figure
        self.fig.patch.set_facecolor('#2b2b2b')
        self.ax.set_facecolor('#2b2b2b')
        self.canvas_chart = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas_chart.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=2)

        # Safety Thresholds - compact
        threshold_frame = ctk.CTkFrame(right, height=90)
        threshold_frame.pack(fill="x", padx=6, pady=3)
        threshold_frame.pack_propagate(False)
        
        ctk.CTkLabel(threshold_frame, text="SAFETY THRESHOLDS", 
                    font=ctk.CTkFont(weight="bold", size=14)).pack(anchor="w", pady=(6,2), padx=8)

        # Create compact threshold items
        thresholds_content = ctk.CTkFrame(threshold_frame, fg_color="transparent")
        thresholds_content.pack(fill="both", expand=True, padx=8, pady=2)

        # Microsleep Warning
        microsleep_frame = ctk.CTkFrame(thresholds_content, fg_color="transparent", height=18)
        microsleep_frame.pack(fill="x", pady=0)
        microsleep_frame.pack_propagate(False)
        ctk.CTkLabel(microsleep_frame, text="• Microsleep", 
                    font=ctk.CTkFont(size=10), anchor="w").pack(side="left")
        ctk.CTkLabel(microsleep_frame, text=f"≥{self.MICROSLEEP_THRESHOLD}s",
                    text_color="gray", font=ctk.CTkFont(size=9)).pack(side="right")

        # Drowsiness Threshold  
        drowsiness_frame = ctk.CTkFrame(thresholds_content, fg_color="transparent", height=18)
        drowsiness_frame.pack(fill="x", pady=0)
        drowsiness_frame.pack_propagate(False)
        ctk.CTkLabel(drowsiness_frame, text="• Drowsiness", 
                    font=ctk.CTkFont(size=10), anchor="w").pack(side="left")
        ctk.CTkLabel(drowsiness_frame, text=f"≥{self.DROWSINESS_THRESHOLD}s", 
                    text_color="gray", font=ctk.CTkFont(size=9)).pack(side="right")

        # Emergency Threshold
        emergency_frame = ctk.CTkFrame(thresholds_content, fg_color="transparent", height=18)
        emergency_frame.pack(fill="x", pady=0)
        emergency_frame.pack_propagate(False)
        ctk.CTkLabel(emergency_frame, text="• Emergency", 
                    font=ctk.CTkFont(size=10), anchor="w").pack(side="left")
        ctk.CTkLabel(emergency_frame, text=f"≥{self.EMERGENCY_THRESHOLD}s", 
                    text_color="gray", font=ctk.CTkFont(size=9)).pack(side="right")

        # Footer 
        footer = ctk.CTkFrame(right, fg_color="transparent", height=40)
        footer.pack(side="bottom", fill="x", padx=6, pady=2)
        footer.pack_propagate(False)
        
        ctk.CTkLabel(footer, text="⚡ AI-powered drowsiness detection", 
                    text_color="lightblue", font=ctk.CTkFont(size=9)).pack(pady=1)
        ctk.CTkLabel(footer, text="⚠️ Safety assistant - Not medical device", 
                    text_color="gray", font=ctk.CTkFont(size=9)).pack(pady=1)

    def _scan_alarms(self):
        if not os.path.isdir(ASSETS_DIR):
            return []
        files = [f for f in os.listdir(ASSETS_DIR) if f.lower().endswith(".wav")]
        full_paths = [os.path.join(ASSETS_DIR, f) for f in files]
        return full_paths

    def on_alarm_change(self, val):
        self.selected_alarm = val
        if os.path.isfile(self.selected_alarm):
            try:
                self.alarm_sound = pygame.mixer.Sound(self.selected_alarm)
                self.alarm_sound.set_volume(self.alarm_volume)
            except Exception:
                pass

    def set_volume(self, v):
        self.alarm_volume = float(v)
        if self.alarm_sound:
            try:
                self.alarm_sound.set_volume(self.alarm_volume)
            except Exception:
                pass

    def _toggle_overlay(self):
        self.show_overlays = not self.show_overlays
        self.overlay_btn.configure(text="Hide Overlays" if self.show_overlays else "Show Overlays")

    def _get_alert_level_color(self, level):
        colors = {
            "NORMAL": "green", 
            "MICROSLEEP": "orange", 
            "DROWSINESS": "red", 
            "EMERGENCY": "darkred",
            "HEAD_TILT": "purple"
        }
        return colors.get(level, "green")

    def _update_alert_display(self, alert_level, eye_elapsed_time=0.0, head_tilt_time=0.0):
        # Ensure GUI update runs on main thread
        def _update():
            self.current_alert_level = alert_level
            color = self._get_alert_level_color(alert_level)
            alert_icons = {
                "NORMAL": "✅ ALL CLEAR",
                "MICROSLEEP": "⚠️ MICROSLEEP DETECTED",
                "DROWSINESS": "🚨 DROWSINESS ALERT", 
                "EMERGENCY": "🚑 EMERGENCY ALERT",
            }
            self.lbl_alert.configure(text=alert_icons.get(alert_level, "ALL CLEAR"), text_color=color)
            self.lbl_eye_closed.configure(text=f"Eyes: {eye_elapsed_time:.1f}s")
            self.lbl_head_tilt.configure(text=f"Head: {head_tilt_time:.1f}s")
        self.after(0, _update)

    def start_session(self):
        if self.running:
            return
        self.running = True
        self.session_start = datetime.now()
        self.status_label.configure(text="🚦 Status: Starting camera...")
        self.fatigue_history.clear()
        try:
            self.detector.reset()
        except Exception:
            pass
        self.alarm_active = False
        self.current_alert_level = "NORMAL"
        self._update_alert_display("NORMAL")
        # Start camera thread
        self.camera_thread = threading.Thread(target=self._camera_capture_loop, daemon=True)
        self.camera_thread.start()
        # Start processing thread
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        self.status_label.configure(text="🚦 Status: Active Monitoring - AI Analysis Running")

    def stop_session(self):
        self.running = False
        self.status_label.configure(text="🚦 Status: Stopping...")
        # Give threads a moment
        time.sleep(0.2)
        try:
            if self.alarm_channel and self.alarm_channel.get_busy():
                self.alarm_channel.stop()
        except Exception:
            pass
        self.alarm_active = False
        self.current_alert_level = "NORMAL"
        self._update_alert_display("NORMAL")
        self.status_label.configure(text="🚦 Status: Monitoring Stopped")

    def on_close(self):
        self.stop_session()
        time.sleep(0.5)
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        self.destroy()

    def _camera_capture_loop(self):
        """Dedicated thread for camera capture only"""
        try:
            # Try different camera backends
            backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
            for backend in backends:
                try:
                    self.cap = cv2.VideoCapture(0, backend)
                except Exception:
                    self.cap = cv2.VideoCapture(0)
                if self.cap and self.cap.isOpened():
                    break
            if not self.cap or not self.cap.isOpened():
                self.after(0, lambda: self.status_label.configure(text="🚦 Status: Camera not detected"))
                self.running = False
                return

            # Simple camera configuration
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, self.FPS)

            while self.running:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    # small sleep to avoid tight loop
                    time.sleep(0.01)
                    continue

                # Flip frame for mirror effect
                frame = cv2.flip(frame, 1)

                # Store frame for processing
                with self.frame_lock:
                    self.latest_frame = frame.copy()
                    self.new_frame_available.set()

                # small sleep to yield
                time.sleep(1.0 / max(self.FPS, 15))

        except Exception as e:
            self.after(0, lambda: self.status_label.configure(text=f"🚦 Status: Camera error - {str(e)}"))
            self.running = False
        finally:
            try:
                if self.cap and self.cap.isOpened():
                    self.cap.release()
            except Exception:
                pass

    def _processing_loop(self):
        """Dedicated thread for processing and GUI updates"""
        eye_closed_start_time = None
        head_tilt_start_time = None
        BLINK_LIMIT = 0.18

        last_update_time = 0
        update_interval = 0.1  # Update GUI every 100ms

        while self.running:
            try:
                # Wait for new frame
                if self.new_frame_available.wait(timeout=0.2):
                    with self.frame_lock:
                        if self.latest_frame is None:
                            self.new_frame_available.clear()
                            continue
                        frame = self.latest_frame.copy()
                    self.new_frame_available.clear()
                else:
                    continue

                # Process frame
                landmarks = self.detector.get_landmarks(frame)
                display_frame = frame.copy()

                if landmarks is None:
                    # No face detected - stop alarms and reset timers on main thread
                    if self.alarm_channel and self.alarm_channel.get_busy():
                        try:
                            self.alarm_channel.stop()
                        except Exception:
                            pass
                        self.alarm_active = False

                    eye_closed_start_time = None
                    head_tilt_start_time = None

                    current_time = time.time()
                    if current_time - last_update_time >= update_interval:
                        # Update video and metrics on main thread
                        self.after(0, lambda f=display_frame.copy(): self._update_video_display(f))
                        self.after(0, lambda: self._update_metrics_display(0.0, 0.0, 0.0, "Not detected", 0.0, 0.0))
                        last_update_time = current_time
                    continue

                # Extract features
                left_eye = landmarks[self.detector.left_eye_idx]
                right_eye = landmarks[self.detector.right_eye_idx]
                mouth = landmarks[self.detector.mouth_idx]

                try:
                    left_eye_pts = np.array([[int(p[0]), int(p[1])] for p in left_eye])
                    right_eye_pts = np.array([[int(p[0]), int(p[1])] for p in right_eye])
                    mouth_pts = np.array([[int(p[0]), int(p[1])] for p in mouth])
                except Exception:
                    continue

                ear = self.detector.compute_ear(left_eye_pts, right_eye_pts)
                mar = self.detector.compute_mar(mouth_pts)
                head_down, looking_away, head_tilted = self.detector.head_pose_estimation(landmarks)
                fatigue = self.detector.compute_fatigue(ear, mar, head_down, looking_away, head_tilted)

                # Update timers
                eye_elapsed_time, eye_closed_start_time = self._update_eye_timer(ear, eye_closed_start_time, BLINK_LIMIT)
                head_tilt_elapsed_time, head_tilt_start_time = self._update_head_tilt_timer(head_tilted, ear, head_tilt_start_time)

                # Update fatigue history
                self.fatigue_history.append(fatigue)
                if len(self.fatigue_history) > 200:  # Reduced history length
                    self.fatigue_history = self.fatigue_history[-200:]

                # Determine alert level
                alert_level = self._determine_alert_level(eye_elapsed_time, head_tilt_elapsed_time, fatigue, head_tilted, ear)

                # Handle alarms
                self._handle_alarms(alert_level)

                # Update display frame with overlay
                if self.show_overlays:
                    display_frame = self._add_overlay(display_frame, landmarks, alert_level)

                # Update GUI at controlled rate on main thread to avoid flicker/crash
                current_time = time.time()
                if current_time - last_update_time >= update_interval:
                    self.after(0, lambda f=display_frame.copy(): self._update_video_display(f))
                    self.after(0, lambda e=ear, m=mar, fat=fatigue, hs=self._get_head_status(head_down, looking_away, head_tilted), et=eye_elapsed_time, ht=head_tilt_elapsed_time: self._update_metrics_display(e, m, fat, hs, et, ht))
                    self.after(0, lambda al=alert_level, et=eye_elapsed_time, ht=head_tilt_elapsed_time: self._update_alert_display(al, et, ht))
                    last_update_time = current_time

                # Update chart less frequently
                if len(self.fatigue_history) % 20 == 0:
                    self.after(0, self._update_chart)

            except Exception as e:
                print(f"Processing error: {e}")
                continue

    def _update_eye_timer(self, ear, eye_closed_start_time, blink_limit):
        """Update eye closed timer with blink filtering"""
        eye_elapsed_time = 0.0
        if ear < self.EAR_THRESHOLD:
            if eye_closed_start_time is None:
                eye_closed_start_time = time.time()
            eye_elapsed_time = time.time() - eye_closed_start_time
        else:
            if eye_closed_start_time is not None and (time.time() - eye_closed_start_time) < blink_limit:
                eye_elapsed_time = 0.0
            eye_closed_start_time = None
            eye_elapsed_time = 0.0
        return eye_elapsed_time, eye_closed_start_time

    def _update_head_tilt_timer(self, head_tilted, ear, head_tilt_start_time):
        """Update head tilt timer only when eyes are closed"""
        head_tilt_elapsed_time = 0.0
        if head_tilted and ear < self.EAR_THRESHOLD:
            if head_tilt_start_time is None:
                head_tilt_start_time = time.time()
            head_tilt_elapsed_time = time.time() - head_tilt_start_time
        else:
            head_tilt_start_time = None
            head_tilt_elapsed_time = 0.0
        return head_tilt_elapsed_time, head_tilt_start_time

    def _get_head_status(self, head_down, looking_away, head_tilted):
        """Get head status string"""
        if head_down:
            return "Head Down"
        elif looking_away:
            return "Looking Away"  
        elif head_tilted:
            return "Head Tilted"
        return "Normal"

    def _determine_alert_level(self, eye_elapsed_time, head_tilt_elapsed_time, fatigue, head_tilted, ear):
        """Determine the appropriate alert level"""
        # Priority 1: Head tilt with closed eyes
        if head_tilted and ear < self.EAR_THRESHOLD and head_tilt_elapsed_time >= self.HEAD_TILT_THRESHOLD:
            return "HEAD_TILT"
        # Priority 2: Eye closure alerts
        elif eye_elapsed_time >= self.EMERGENCY_THRESHOLD:
            return "EMERGENCY"
        elif eye_elapsed_time >= self.DROWSINESS_THRESHOLD:
            return "DROWSINESS"
        elif eye_elapsed_time >= self.MICROSLEEP_THRESHOLD:
            return "MICROSLEEP"
        # Priority 3: Fatigue-based alerts
        elif fatigue >= 85:
            return "EMERGENCY"
        elif fatigue >= 70:
            return "DROWSINESS"
        elif fatigue >= 50:
            return "MICROSLEEP"
        else:
            return "NORMAL"

    def _handle_alarms(self, alert_level):
        """Handle alarm sounds based on alert level"""
        should_alarm = alert_level in ["MICROSLEEP", "DROWSINESS", "EMERGENCY", "HEAD_TILT"]
        if not self.alarm_channel:
            # no audio available
            return
        if should_alarm:
            if not self.alarm_active and self.alarm_sound:
                try:
                    self.alarm_channel.play(self.alarm_sound, loops=-1)
                    self.alarm_active = True
                except Exception:
                    pass
        else:
            if self.alarm_active:
                try:
                    self.alarm_channel.stop()
                except Exception:
                    pass
                self.alarm_active = False

    def _add_overlay(self, frame, landmarks, alert_level):
        """Add overlay to frame"""
        xs = landmarks[:,0]
        ys = landmarks[:,1]
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()), int(ys.max())

        box_colors = {
            "NORMAL": (0, 255, 0),
            "MICROSLEEP": (0, 165, 255),
            "DROWSINESS": (0, 0, 255),
            "EMERGENCY": (128, 0, 128),
            "HEAD_TILT": (255, 0, 255)
        }
        box_color = box_colors.get(alert_level, (0, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
        if alert_level != "NORMAL":
            cv2.putText(frame, "ALERT!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, box_color, 2)
        return frame

    def _update_video_display(self, frame):
        """Update video display in main thread"""
        try:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            img = img.resize((720, 405))
            # convert to CTkImage on main thread only
            self.current_image = ctk.CTkImage(light_image=img, dark_image=img, size=(720, 405))
            self.video_label.configure(image=self.current_image, text="")
        except Exception as e:
            print(f"Video update error: {e}")

    def _update_metrics_display(self, ear, mar, fatigue, head_status, eye_elapsed_time, head_tilt_time):
        """Update metrics display"""
        self.lbl_fatigue.configure(text=f"Fatigue: {fatigue:.2f}%")
        self.lbl_ear.configure(text=f"EAR: {ear:.3f}")
        self.lbl_mar.configure(text=f"MAR: {mar:.3f}")
        self.lbl_head.configure(text=f"Head: {head_status}")
        self.lbl_eye_closed.configure(text=f"Eyes: {eye_elapsed_time:.1f}s")
        self.lbl_head_tilt.configure(text=f"Head: {head_tilt_time:.1f}s")

    def _update_chart(self):
        """Update the fatigue chart with white color"""
        try:
            self.ax.clear()
            if len(self.fatigue_history) > 0:
                arr = np.array(self.fatigue_history[-100:])
                # Change graph color to white
                self.ax.plot(arr, linewidth=2.0, alpha=0.8, color='white')
                # Change threshold line to yellow for better visibility
                self.ax.axhline(y=self.FATIGUE_THRESHOLD, linestyle='--', alpha=0.7, linewidth=1.5, color='yellow')
                self.ax.set_ylim(0, 100)
                self.ax.set_title("Fatigue Level", fontsize=12, pad=10, color='white')
                self.ax.set_ylabel("Fatigue %", fontsize=10, color='white')
                self.ax.set_xlabel("Time", fontsize=10, color='white')
                
                # Set tick colors to white
                self.ax.tick_params(axis='x', colors='white')
                self.ax.tick_params(axis='y', colors='white')
                
                # Set grid with lighter color for better visibility
                self.ax.grid(True, alpha=0.3, color='lightgray')
                
                # Set spine colors to white
                for spine in self.ax.spines.values():
                    spine.set_color('white')
                    spine.set_alpha(0.5)
            self.canvas_chart.draw()
        except Exception as e:
            print(f"Chart update error: {e}")


def main():
    app = VigilantEye()
    app.mainloop()

if __name__ == "__main__":
    main()