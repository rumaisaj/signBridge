from pathlib import Path

import cv2
import mediapipe as mp

DATASET_DIR = Path("datasets/raw/asl_alphabet_train/asl_alphabet_train")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5,
)

# Take the first 50 images of letter A
letter_folder = DATASET_DIR / "A"
image_files = sorted(letter_folder.glob("*.jpg"))[:50]

if not image_files:
    print("No images found in:", letter_folder)
else:
    detected = 0
    saved_example = False

    for image_path in image_files:
        image = cv2.imread(str(image_path))
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_image)

        if result.multi_hand_landmarks:
            detected += 1
            hand = result.multi_hand_landmarks[0]

            # For the first detected image, print details and save a picture
            if not saved_example:
                print("Example image:", image_path.name)
                print("Number of landmarks:", len(hand.landmark))
                wrist = hand.landmark[0]
                print(f"Wrist point (x, y, z): {wrist.x:.3f}, {wrist.y:.3f}, {wrist.z:.3f}")

                mp_draw.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS)
                save_path = OUTPUT_DIR / "landmark_test.jpg"
                cv2.imwrite(str(save_path), image)
                print("Saved picture with landmarks to:", save_path)
                saved_example = True

    print()
    print(f"Hand detected in {detected} out of {len(image_files)} images of letter A")

hands.close()