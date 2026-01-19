import cv2
import mediapipe as mp
import numpy as np
import pygame

# 1. Initialize Sound
pygame.mixer.init()
try:
    pygame.mixer.music.load("alarm.wav.mp3") 
except:
    print("Sound file not found.")

# 2. Setup AI
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# 3. Thresholds
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.50
CONSECUTIVE_FRAMES = 20
counter = 0

def get_coords(landmarks, indices, iw, ih):
    return np.array([(int(landmarks[i].x * iw), int(landmarks[i].y * ih)) for i in indices])

def calculate_ratio(coords):
    v1 = np.linalg.norm(coords[1] - coords[5])
    v2 = np.linalg.norm(coords[2] - coords[4])
    h = np.linalg.norm(coords[0] - coords[3])
    return (v1 + v2) / (2.0 * h)

def draw_styled_box(frame, coords, color, label, padding=15):
    """Draws a larger bounding box with dynamic text."""
    x, y, w, h = cv2.boundingRect(coords)
    # Apply padding to make the box bigger
    cv2.rectangle(frame, (x - padding, y - padding), (x + w + padding, y + h + padding), color, 2)
    # Draw label text just above the padded box
    cv2.putText(frame, label, (x - padding, y - padding - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    ih, iw, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # Define Indices
        left_eye_idx = [362, 385, 387, 263, 373, 380]
        right_eye_idx = [33, 160, 158, 133, 153, 144]
        mouth_idx = [78, 81, 13, 308, 14, 178]

        l_eye_coords = get_coords(landmarks, left_eye_idx, iw, ih)
        r_eye_coords = get_coords(landmarks, right_eye_idx, iw, ih)
        m_coords = get_coords(landmarks, mouth_idx, iw, ih)

        # 5. Calculate Ratios
        avg_ear = (calculate_ratio(l_eye_coords) + calculate_ratio(r_eye_coords)) / 2.0
        mar = calculate_ratio(m_coords)

        # 6. Determine Status and Colors
        eye_status = "CLOSED" if avg_ear < EAR_THRESHOLD else "OPEN"
        eye_color = (0, 0, 255) if eye_status == "CLOSED" else (0, 255, 0)
        
        mouth_status = "YAWNING" if mar > MAR_THRESHOLD else "NORMAL"
        mouth_color = (0, 0, 255) if mouth_status == "YAWNING" else (0, 255, 0)

        # 7. Draw the Bigger Boxes
        draw_styled_box(frame, l_eye_coords, eye_color, eye_status, padding=15)
        draw_styled_box(frame, r_eye_coords, eye_color, eye_status, padding=15)
        draw_styled_box(frame, m_coords, mouth_color, mouth_status, padding=20)

        # 8. Alert Logic
        if eye_status == "CLOSED" or mouth_status == "YAWNING":
            counter += 1
            if counter >= CONSECUTIVE_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!", (iw//2-150, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 2)
                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.play()
        else:
            counter = 0
            pygame.mixer.music.stop()

    cv2.imshow('Driver Monitoring System', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
    