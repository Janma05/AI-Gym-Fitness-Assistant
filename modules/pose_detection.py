import cv2
import mediapipe as mp
import numpy as np

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


def run_pose_detection():
    try:
        mp_pose = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils
        pose = mp_pose.Pose()
    except Exception as e:
        print("❌ MediaPipe error:", e)
        return

    cap = cv2.VideoCapture(0)

    # ✅ check camera
    if not cap.isOpened():
        print("❌ Camera not opening")
        return

    counter = 0
    stage = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # convert color
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark

                # get points
                hip = [landmarks[23].x, landmarks[23].y]
                knee = [landmarks[25].x, landmarks[25].y]
                ankle = [landmarks[27].x, landmarks[27].y]

                angle = calculate_angle(hip, knee, ankle)

                # rep logic
                if angle > 160:
                    stage = "UP"
                if angle < 90 and stage == "UP":
                    stage = "DOWN"
                    counter += 1

                # draw landmarks
                mp_drawing.draw_landmarks(
                    image,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                # show angle
                cv2.putText(image, str(int(angle)),
                            tuple(np.multiply(knee, [640, 480]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

        except:
            pass

        # UI display
        cv2.rectangle(image, (0,0), (250,100), (0,0,0), -1)

        cv2.putText(image, 'REPS', (15,20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(image, str(counter), (15,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

        cv2.putText(image, stage if stage else "", (120,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        cv2.imshow("AI Trainer - Press ESC to Exit", image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# ✅ VERY IMPORTANT (so subprocess works)
if __name__ == "__main__":
    run_pose_detection()