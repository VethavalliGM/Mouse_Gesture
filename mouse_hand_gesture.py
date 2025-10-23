import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Get screen size
screen_width, screen_height = pyautogui.size()

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

# Variables for smoothing cursor movement
prev_x, prev_y = 0, 0
smoothening = 7

# Variables for click state
click_down = False
right_click_down = False
click_delay = 0.3  # seconds between clicks
last_click_time = 0
last_right_click_time = 0

def distance(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)  # mirror image
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    h, w, _ = img.shape

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]

        # Get landmark positions
        lm_list = []
        for id, lm in enumerate(hand_landmarks.landmark):
            lm_x, lm_y = int(lm.x * w), int(lm.y * h)
            lm_list.append((lm_x, lm_y))

        # Index fingertip position (landmark 8)
        ix, iy = lm_list[8]

        # Thumb tip position (landmark 4)
        tx, ty = lm_list[4]

        # Middle finger tip position (landmark 12)
        mx, my = lm_list[12]

        # Draw landmarks and connections
        mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Move cursor based on index fingertip
        screen_x = np.interp(ix, (0, w), (0, screen_width))
        screen_y = np.interp(iy, (0, h), (0, screen_height))

        # Smooth the cursor movement
        curr_x = prev_x + (screen_x - prev_x) / smoothening
        curr_y = prev_y + (screen_y - prev_y) / smoothening

        # Move mouse (flip x axis for natural movement)
        pyautogui.moveTo(screen_width - curr_x, curr_y)

        prev_x, prev_y = curr_x, curr_y

        # Calculate distances for gestures
        dist_thumb_index = distance((tx, ty), (ix, iy))
        dist_thumb_middle = distance((tx, ty), (mx, my))

        current_time = time.time()

        # Left click gesture: thumb & index finger pinch
        if dist_thumb_index < 40:
            cv2.circle(img, ((tx + ix) // 2, (ty + iy) // 2), 15, (0, 255, 0), cv2.FILLED)
            if not click_down and (current_time - last_click_time) > click_delay:
                pyautogui.click()
                click_down = True
                last_click_time = current_time
        else:
            click_down = False

        # Right click gesture: thumb & middle finger pinch
        if dist_thumb_middle < 40:
            cv2.circle(img, ((tx + mx) // 2, (ty + my) // 2), 15, (0, 0, 255), cv2.FILLED)
            if not right_click_down and (current_time - last_right_click_time) > click_delay:
                pyautogui.click(button='right')
                right_click_down = True
                last_right_click_time = current_time
        else:
            right_click_down = False

    cv2.putText(img, "Press 'q' to quit", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Hand Gesture Mouse Control", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
