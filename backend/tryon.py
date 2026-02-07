import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

# Create pose ONCE
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,  # VERY IMPORTANT (fast)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def process_frame(frame, cloth_path):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        return frame

    lm = results.pose_landmarks.landmark

    l_sh = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    r_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    l_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]

    ls_x, ls_y = int(l_sh.x * w), int(l_sh.y * h)
    rs_x = int(r_sh.x * w)
    lh_y = int(l_hip.y * h)

    shoulder_width = abs(rs_x - ls_x)
    torso_height = abs(lh_y - ls_y)

    if shoulder_width < 50 or torso_height < 50:
        return frame

    # Load shirt
    shirt = cv2.imread(cloth_path, cv2.IMREAD_UNCHANGED)
    if shirt is None:
        return frame

    sw = int(shoulder_width * 1.3)
    sh = int(torso_height * 1.1)
    shirt = cv2.resize(shirt, (sw, sh))

    if shirt.shape[2] == 3:
        alpha = np.ones((sh, sw), dtype=np.uint8) * 255
        shirt = np.dstack((shirt, alpha))

    alpha = shirt[:, :, 3] / 255.0
    shirt_rgb = shirt[:, :, :3]

    # 🔑 Better position (centered on chest)
    x = int((ls_x + rs_x) / 2 - sw / 2)
    y = int(ls_y + torso_height * 0.1)

    if x < 0 or y < 0 or x + sw > w or y + sh > h:
        return frame

    for c in range(3):
        frame[y:y+sh, x:x+sw, c] = (
            alpha * shirt_rgb[:, :, c] +
            (1 - alpha) * frame[y:y+sh, x:x+sw, c]
        )

    cv2.putText(frame, "Virtual Try-On (Prototype)",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    return frame
