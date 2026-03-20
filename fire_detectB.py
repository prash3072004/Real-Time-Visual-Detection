import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import time
from collections import deque

# ============================================
# FIRE DETECTION SYSTEM
# Electrothon Project
# YOLOv8 Only + Growth Rate Threat Detection
# ============================================

model = YOLO("fire_model.pt")

# ---- Configuration ----
SOURCE = "fire_video2.mp4"
CONFIDENCE_THRESHOLD = 0.10
FIRE_PERSISTENCE = 8

# Threat levels based on growth rate
GROWTH_HISTORY = 15
THREAT_LOW    = 0.01    # >1% growth/frame
THREAT_MEDIUM = 0.03    # >3% growth/frame
THREAT_HIGH   = 0.06    # >6% growth/frame

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_fps = cap.get(cv2.CAP_PROP_FPS)
total_duration = total_frames / video_fps

prev_time = 0
fire_frame_count = 0
alert_blink = 0
paused = False
current_frame = 0

area_history = deque(maxlen=GROWTH_HISTORY)
threat_level = "NONE"
growth_rate = 0

def format_time(seconds):
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"

def draw_transparent_rect(frame, x1, y1, x2, y2, color, alpha=0.6):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

def draw_corner_box(frame, x1, y1, x2, y2, color, thickness=2, corner_len=20):
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness)
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness)
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness)

def get_threat_color(level):
    if level == "HIGH":     return (0, 0, 255)
    if level == "MEDIUM":   return (0, 100, 255)
    if level == "LOW":      return (0, 200, 255)
    if level == "MONITORING": return (0, 220, 180)
    return (0, 180, 80)

def calculate_growth_rate(history):
    if len(history) < 2:
        return 0
    hist = list(history)
    rates = []
    for i in range(1, len(hist)):
        if hist[i-1] > 0:
            rates.append((hist[i] - hist[i-1]) / hist[i-1])
    return sum(rates) / len(rates) if rates else 0

def get_threat_level(growth):
    if growth >= THREAT_HIGH:   return "HIGH"
    if growth >= THREAT_MEDIUM: return "MEDIUM"
    if growth >= THREAT_LOW:    return "LOW"
    return "MONITORING"

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0
            area_history.clear()
            continue
        current_frame += 1

    alert_blink = (alert_blink + 1) % 20
    frame = cv2.resize(frame, (1280, 720))
    H, W = frame.shape[:2]
    frame_area = H * W

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if not paused else 0
    prev_time = curr_time

    # ============================================
    # YOLOv8 Detection Only
    # ============================================
    results = model(frame, verbose=False)
    yolo_detected = False
    max_confidence = 0
    total_fire_area = 0
    box_count = 0

    for r in results:
        for box in r.boxes:
            confidence = box.conf[0]
            label = model.names[int(box.cls[0])]

            if confidence > CONFIDENCE_THRESHOLD:
                yolo_detected = True
                box_count += 1
                max_confidence = max(max_confidence, float(confidence))
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Track fire area
                box_area = (x2 - x1) * (y2 - y1)
                total_fire_area += box_area / frame_area

                box_color = get_threat_color(threat_level)

                # Transparent fill
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, -1)
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

                # Corner brackets
                draw_corner_box(frame, x1, y1, x2, y2, box_color, 2)

                # Label
                label_text = f"{label.upper()} {confidence:.0%}"
                text_w = len(label_text) * 11
                cv2.rectangle(frame, (x1, y1 - 28), (x1 + text_w, y1), box_color, -1)
                cv2.putText(frame, label_text, (x1 + 4, y1 - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)

    # ============================================
    # THREAT LEVEL — GROWTH RATE ONLY
    # ============================================
    if yolo_detected:
        fire_frame_count = FIRE_PERSISTENCE
        area_history.append(total_fire_area)
        growth_rate = calculate_growth_rate(area_history)
        threat_level = get_threat_level(growth_rate)
    elif fire_frame_count > 0:
        fire_frame_count -= 1
        if fire_frame_count == 0:
            threat_level = "NONE"
            growth_rate = 0
            area_history.clear()

    show_fire = fire_frame_count > 0
    threat_color = get_threat_color(threat_level)

    # ============================================
    # UI OVERLAY
    # ============================================

    # ---- Top Bar ----
    draw_transparent_rect(frame, 0, 0, W, 60, (0, 0, 0), 0.75)
    cv2.line(frame, (0, 60), (W, 60), (50, 50, 50), 1)

    cv2.rectangle(frame, (0, 0), (5, 60), threat_color, -1)

    cv2.putText(frame, "FIRE DETECTION SYSTEM  —  YOLO MODE", (14, 18),
        cv2.FONT_HERSHEY_DUPLEX, 0.5, (160, 160, 160), 1)

    if show_fire:
        if threat_level == "HIGH":
            s_color = (0, 0, 255) if alert_blink < 10 else (0, 40, 160)
            cv2.putText(frame, "⚠  HIGH THREAT — EVACUATE!", (14, 50),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, s_color, 2)
        elif threat_level == "MEDIUM":
            cv2.putText(frame, "⚠  MEDIUM THREAT — ALERT!", (14, 50),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 100, 255), 2)
        elif threat_level == "LOW":
            cv2.putText(frame, "⚠  LOW THREAT — MONITOR", (14, 50),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 200, 255), 2)
        else:
            cv2.putText(frame, "●  FIRE DETECTED — MONITORING", (14, 50),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 220, 180), 2)
    else:
        cv2.putText(frame, "●  ALL CLEAR", (14, 50),
            cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 180, 80), 2)

    cv2.putText(frame, f"FPS {fps:.0f}", (W - 110, 20),
        cv2.FONT_HERSHEY_DUPLEX, 0.45, (100, 100, 100), 1)

    if yolo_detected:
        cv2.putText(frame, "YOLO", (W - 110, 45),
            cv2.FONT_HERSHEY_DUPLEX, 0.45, (80, 180, 255), 1)

    # ---- Fire Analysis Panel ----
    if show_fire:
        panel_x = W - 230
        panel_y = 70
        draw_transparent_rect(frame, panel_x, panel_y,
            W - 10, panel_y + 140, (0, 0, 0), 0.70)
        cv2.rectangle(frame, (panel_x, panel_y),
            (W - 10, panel_y + 140), (60, 60, 60), 1)
        cv2.rectangle(frame, (panel_x, panel_y),
            (W - 10, panel_y + 22), threat_color, -1)

        cv2.putText(frame, "FIRE ANALYSIS", (panel_x + 8, panel_y + 15),
            cv2.FONT_HERSHEY_DUPLEX, 0.42, (255, 255, 255), 1)

        cv2.putText(frame, f"Detections  : {box_count}",
            (panel_x + 8, panel_y + 40),
            cv2.FONT_HERSHEY_DUPLEX, 0.4, (200, 200, 200), 1)

        cv2.putText(frame, f"Fire Area   : {total_fire_area:.2%}",
            (panel_x + 8, panel_y + 60),
            cv2.FONT_HERSHEY_DUPLEX, 0.4, (200, 200, 200), 1)

        cv2.putText(frame, f"Growth Rate : {growth_rate:.2%}/f",
            (panel_x + 8, panel_y + 80),
            cv2.FONT_HERSHEY_DUPLEX, 0.4,
            (0, 0, 255) if growth_rate >= THREAT_HIGH else (200, 200, 200), 1)

        # Threat level bar
        cv2.putText(frame, "THREAT LEVEL", (panel_x + 8, panel_y + 105),
            cv2.FONT_HERSHEY_DUPLEX, 0.38, (150, 150, 150), 1)

        bar_x = panel_x + 8
        bar_y = panel_y + 112
        bar_w = W - 28 - panel_x
        bar_h = 10

        cv2.rectangle(frame, (bar_x, bar_y),
            (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)

        threat_fill = {"MONITORING": 0.15, "LOW": 0.35,
                       "MEDIUM": 0.65, "HIGH": 1.0}
        fill = threat_fill.get(threat_level, 0)
        cv2.rectangle(frame, (bar_x, bar_y),
            (bar_x + int(fill * bar_w), bar_y + bar_h), threat_color, -1)
        cv2.rectangle(frame, (bar_x, bar_y),
            (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)

        cv2.putText(frame, threat_level,
            (panel_x + 8, panel_y + 135),
            cv2.FONT_HERSHEY_DUPLEX, 0.42, threat_color, 1)

    # ---- Bottom Player Bar ----
    player_bar_h = 80
    draw_transparent_rect(frame, 0, H - player_bar_h, W, H, (0, 0, 0), 0.80)
    cv2.line(frame, (0, H - player_bar_h), (W, H - player_bar_h), (50, 50, 50), 1)

    pb_x = 15
    pb_y = H - player_bar_h + 12
    pb_w = W - 30
    pb_h = 4
    progress = current_frame / total_frames if total_frames > 0 else 0

    cv2.rectangle(frame, (pb_x, pb_y), (pb_x + pb_w, pb_y + pb_h), (60, 60, 60), -1)

    if show_fire:
        seg_x = pb_x + int(progress * pb_w)
        cv2.rectangle(frame, (max(pb_x, seg_x - 10), pb_y - 1),
            (min(pb_x + pb_w, seg_x + 10), pb_y + pb_h + 1), threat_color, -1)

    fill_color = threat_color if show_fire else (80, 80, 80)
    cv2.rectangle(frame, (pb_x, pb_y),
        (pb_x + int(progress * pb_w), pb_y + pb_h), fill_color, -1)

    dot_x = pb_x + int(progress * pb_w)
    cv2.circle(frame, (dot_x, pb_y + pb_h // 2), 7, (255, 255, 255), -1)
    cv2.circle(frame, (dot_x, pb_y + pb_h // 2), 5, threat_color, -1)

    current_time = current_frame / video_fps if video_fps > 0 else 0
    time_text = f"{format_time(current_time)}  /  {format_time(total_duration)}"
    cv2.putText(frame, time_text, (pb_x, H - player_bar_h + 42),
        cv2.FONT_HERSHEY_DUPLEX, 0.5, (180, 180, 180), 1)

    play_icon = "⏸ PAUSE" if paused else "▶ PLAY"
    cv2.putText(frame, play_icon, (pb_x, H - player_bar_h + 65),
        cv2.FONT_HERSHEY_DUPLEX, 0.45, (120, 120, 120), 1)

    if show_fire and max_confidence > 0:
        conf_x = W - 320
        conf_y = H - player_bar_h + 30
        conf_w = 300
        conf_h = 10
        cv2.rectangle(frame, (conf_x, conf_y),
            (conf_x + conf_w, conf_y + conf_h), (40, 40, 40), -1)
        fill_w = int(max_confidence * conf_w)
        cv2.rectangle(frame, (conf_x, conf_y),
            (conf_x + fill_w, conf_y + conf_h), threat_color, -1)
        cv2.rectangle(frame, (conf_x, conf_y),
            (conf_x + conf_w, conf_y + conf_h), (80, 80, 80), 1)
        cv2.putText(frame, f"CONFIDENCE  {max_confidence:.0%}",
            (conf_x, conf_y - 5), cv2.FONT_HERSHEY_DUPLEX, 0.42, (150, 150, 150), 1)

    cv2.putText(frame, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
        (W - 320, H - player_bar_h + 65),
        cv2.FONT_HERSHEY_DUPLEX, 0.42, (80, 80, 80), 1)

    # ---- Alerts (uncomment when ready) ----
    # if show_fire:
    #     winsound.Beep(1000, 200)
    #     with open("fire_log.txt", "a") as f:
    #         f.write(f"{threat_level} THREAT at {datetime.now()} - Growth: {growth_rate:.2%}/f\n")

    cv2.imshow("Fire Detection System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        paused = not paused
    elif key == ord('r'):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        current_frame = 0
        area_history.clear()

cap.release()
cv2.destroyAllWindows()