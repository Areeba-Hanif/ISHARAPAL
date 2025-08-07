# backend/app.py

from flask import Flask, jsonify, request
import cv2
import numpy as np
import mediapipe as mp
from predict_tcn import predict, SEQUENCE_LENGTH, FEATURES

app = Flask(__name__)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2)
mp_drawing = mp.solutions.drawing_utils

sequence = []

def extract_keypoints(frame):
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)
    keypoints = []

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
        if len(result.multi_hand_landmarks) == 1:
            keypoints.extend([0] * 63)
    else:
        keypoints = [0] * 126

    return keypoints

@app.route("/predict", methods=["POST"])
def predict_from_webcam():
    cap = cv2.VideoCapture(0)
    predictions = []
    collected = 0

    while collected < SEQUENCE_LENGTH:
        ret, frame = cap.read()
        if not ret:
            break

        keypoints = extract_keypoints(frame)
        sequence.append(keypoints)
        collected += 1

        # Show collection feedback
        cv2.putText(frame, f"Collecting frame {collected}/{SEQUENCE_LENGTH}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Capturing", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(sequence) == SEQUENCE_LENGTH:
        result = predict(sequence)
        sequence.clear()
        return jsonify({"prediction": result})
    else:
        return jsonify({"error": "Not enough frames captured"}), 400

if __name__ == "__main__":
    app.run(debug=True)
