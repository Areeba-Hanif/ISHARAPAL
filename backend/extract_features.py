import os
import cv2
import numpy as np
import mediapipe as mp

# Input (dataset of videos+images) and output (features)
DATA_DIR = r"C:\Users\student\Desktop\IsharaPal\backend\data\Pakistan Sign Language Urdu Alphabets"
OUTPUT_DIR = r"C:\Users\student\Desktop\IsharaPal\backend\data\features"

# Create output directory if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Mediapipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Drawing utils (optional, for debug)
mp_drawing = mp.solutions.drawing_utils


def extract_keypoints(results):
    """Extract 126 keypoints (2 hands × 21 landmarks × 3 coords).
       Pads with zeros if hand(s) missing.
    """
    if not results.multi_hand_landmarks:
        return np.zeros(126)

    keypoints = []
    for hand_landmarks in results.multi_hand_landmarks:
        for lm in hand_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z])

    # If only one hand detected → pad 63 zeros
    if len(results.multi_hand_landmarks) == 1:
        keypoints.extend([0.0] * 63)

    # Ensure exactly 126
    return np.array(keypoints[:126])


def process_video(video_path, seq_length=30):
    """Process a video into a sequence of keypoints."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    success, frame = cap.read()
    while success:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        keypoints = extract_keypoints(results)
        frames.append(keypoints)
        success, frame = cap.read()
    cap.release()

    if len(frames) < seq_length:
        return None  # Skip too short videos

    # Trim or pad to seq_length
    frames = frames[:seq_length]
    return np.array(frames)


def process_image(image_path, seq_length=30):
    """Process an image → replicate keypoints seq_length times."""
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    keypoints = extract_keypoints(results)

    # Repeat same keypoints for seq_length frames
    return np.array([keypoints] * seq_length)


def main():
    total_saved = 0
    labels = os.listdir(DATA_DIR)
    print("Labels found:", labels)

    for label in labels:
        label_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(label_dir):
            continue

        print(f"\n🔍 Processing label: {label}")
        out_label_dir = os.path.join(OUTPUT_DIR, label)
        os.makedirs(out_label_dir, exist_ok=True)

        for idx, file in enumerate(os.listdir(label_dir)):
            file_path = os.path.join(label_dir, file)
            sequence = None

            # Handle videos
            if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                sequence = process_video(file_path, seq_length=30)

            # Handle images
            elif file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                sequence = process_image(file_path, seq_length=30)

            if sequence is None:
                print(f"⏩ Skipped (invalid or too short): {file}")
                continue

            out_path = os.path.join(out_label_dir, f"sample_{idx}.npy")
            np.save(out_path, sequence)
            print(f"✅ Saved: {out_path} (shape: {sequence.shape})")
            total_saved += 1

    print(f"\n✅ Extraction complete. Total valid sequences saved: {total_saved}")


if __name__ == "__main__":
    main()
