import torch
import torch.nn as nn
import mediapipe as mp
import numpy as np
from backend.train_tcn import MLP

def preprocess_landmarks(frame):
    mp_hands = mp.solutions.hands.Hands(static_image_mode=False)
    results = mp_hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        keypoints = []
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y])
        if len(keypoints) == 84:
            return [keypoints]
    return None

def load_model():
    model = MLP(input_size=84, hidden_size=128, num_classes=26)
    model.load_state_dict(torch.load("backend/models/model.pth"))
    model.eval()
    return model
