import cv2
import mediapipe as mp
import numpy as np
import os
import subprocess
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculates the 2D angle between three landmarks."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def detect_shot_type(avg_angle):
    """Categorizes the shot based on elbow extension ranges."""
    if avg_angle > 158: 
        return "Cover / Straight Drive"
    elif 140 <= avg_angle <= 158: 
        return "Defensive Stroke"
    elif 115 <= avg_angle < 140: 
        return "Pull / Cut Shot"
    elif 95 <= avg_angle < 115:
        return "Cramped Defensive / Late Cut"
    else: 
        return "Close to Body / Block"

def process_video(video_path, output_path, report_path):
    cap = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    temp_output = output_path.replace(".mp4", "_temp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))
    
    angles = []
    frames_processed = 0
    
    with mp_pose.Pose(min_detection_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            frames_processed += 1
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                try:
                    lm = results.pose_landmarks.landmark
                    # Using landmarks for the lead arm (Shoulder, Elbow, Wrist)
                    s = [lm[11].x, lm[11].y]
                    e = [lm[13].x, lm[13].y]
                    w = [lm[15].x, lm[15].y]
                    angles.append(calculate_angle(s, e, w))
                except: pass
            out.write(image)
            
    cap.release()
    out.release()

    # FFmpeg conversion for web playback
    try:
        subprocess.run([
            'ffmpeg', '-y', '-i', temp_output, 
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', 'faststart', 
            output_path
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if os.path.exists(temp_output): os.remove(temp_output)
    except Exception as e:
        print(f"FFmpeg conversion failed: {e}")
        os.rename(temp_output, output_path)

    avg_angle = int(np.mean(angles)) if angles else 0
    shot_name = detect_shot_type(avg_angle)
    
    is_compact = avg_angle > (145 if "Drive" in shot_name else 115)
    
    feedback = [
        f"Detected Shot: {shot_name}",
        f"Average Elbow Extension: {avg_angle}°",
        f"Posture Status: {'COMPACT' if is_compact else 'COLLAPSED'}",
        f"Total Frames Analyzed: {frames_processed}"
    ]

    if avg_angle < 110:
        feedback.append("CORRECTION: Arms are too close to the body; find more room to swing.")
    elif 110 <= avg_angle <= 140:
        feedback.append("COACHING: Good controlled pull shot extension.")
    else:
        feedback.append("COACHING: Excellent high-elbow drive position.")
    
    generate_pdf(report_path, feedback, avg_angle, frames_processed)
    return bool(is_compact), feedback

def generate_pdf(path, feedback, avg_angle, frames):
    """Generates the PDF report with centered headings."""
    c = canvas.Canvas(path, pagesize=letter)
    width, height = letter

    # 1. Main Heading (Centered)
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(width / 2, 750, "Cricket Posture Detection System")

    # 2. Subheading (Centered)
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(width / 2, 725, "Report")

    # 3. Decorative Divider
    c.setLineWidth(1)
    c.line(100, 715, width - 100, 715)

    # 4. Metric Line
    c.setFont("Helvetica-Oblique", 11)
    c.drawString(100, 695, f"Analysis metrics: {frames} Frames processed AND {avg_angle}° Avg Elbow Extension")

    # 5. Iterative Feedback
    c.setFont("Helvetica", 12)
    y = 660
    for item in feedback:
        if any(keyword in item for keyword in ["CORRECTION", "COACHING", "RECOMMENDATION"]):
            c.setFont("Helvetica-Bold", 12)
            c.drawString(110, y, f"• {item}")
            c.setFont("Helvetica", 12) 
        else:
            c.drawString(110, y, f"• {item}")
        y -= 25 
        
    c.save()