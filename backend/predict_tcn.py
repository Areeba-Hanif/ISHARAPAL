import numpy as np
import torch
import torch.nn as nn
from model_tcn import TCNModel

SEQUENCE_LENGTH = 30
FEATURES = 126

# Load model
model = TCNModel(input_dim=FEATURES, num_classes=44)  # Make sure this matches the actual number of classes
model.load_state_dict(torch.load("models/tcn_model.pth", map_location=torch.device('cpu')))
model.eval()

# Load label map
label_map_path = "models/label_map.txt"
label_classes = []

with open(label_map_path, "r") as f:
    for line in f:
        idx, label = line.strip().split(",")
        label_classes.append(label)

# Predict function
def predict(sequence):
    sequence = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)  # (1, 30, 126)
    with torch.no_grad():
        output = model(sequence)
        predicted_class = torch.argmax(output, dim=1).item()
        return label_classes[predicted_class]
