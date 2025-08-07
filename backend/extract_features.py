import os
import cv2
import numpy as np
import mediapipe as mp

DATA_DIR = r"C:\Users\student\Desktop\IsharaPal\backend\data\Pakistan Sign Language Urdu Alphabets"
OUTPUT_DIR = r"C:\Users\student\Desktop\IsharaPal\backend\data\features"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2)

# Video and image extensions you expect
video_extensions = [".mp4", ".avi", ".mov"]
image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

def extract_keypoints(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)
    keypoints = []

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
        # If only one hand detected, pad the second hand keypoints
        if len(result.multi_hand_landmarks) == 1:
            keypoints.extend([0] * 63)
    else:
        keypoints = [0] * 126  # No hands detected

    return keypoints

sample_count = 0

labels = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
print(f"Labels found: {labels}")

for label in labels:
    label_path = os.path.join(DATA_DIR, label)
    all_files = os.listdir(label_path)
    print(f"\n🔍 Processing label: {label} ({len(all_files)} files)")

    output_label_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(output_label_dir, exist_ok=True)

    for filename in all_files:
        file_path = os.path.join(label_path, filename)
        ext = os.path.splitext(filename)[1].lower()

        keypoints_seq = []

        # Process video files
        if ext in video_extensions:
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                print(f"⚠️ Warning: Cannot open video file {file_path}, attempting as image.")

            else:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    keypoints = extract_keypoints(frame)
                    keypoints_seq.append(keypoints)
                cap.release()

            # If video failed to open or no frames extracted, try image fallback below

        # Process image files
        if ext in image_extensions or (ext in video_extensions and len(keypoints_seq) == 0):
            # Read as image
            img = cv2.imread(file_path)
            if img is None:
                print(f"⚠️ Warning: Cannot read file as image: {file_path}")
                # Pad with zeros as fallback for one frame
                keypoints_seq = [[0]*126]
            else:
                keypoints = extract_keypoints(img)
                keypoints_seq = [keypoints]

        # For files with other extensions or if no keypoints yet, attempt image read
        if len(keypoints_seq) == 0:
            img = cv2.imread(file_path)
            if img is not None:
                keypoints = extract_keypoints(img)
                keypoints_seq = [keypoints]
            else:
                print(f"⚠️ Warning: Unknown file type or unreadable file {file_path}, padding zeros.")
                keypoints_seq = [[0]*126]

        # Save features
        sequence = np.array(keypoints_seq)
        output_file = os.path.join(output_label_dir, f"sample_{sample_count}.npy")
        np.save(output_file, sequence)
        print(f"✅ Saved: {output_file} (length: {len(keypoints_seq)} frames)")
        sample_count += 1

print(f"\n✅ Extraction complete. Total valid sequences saved: {sample_count}")
