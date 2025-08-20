import os
import sys
import json
import numpy as np
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from torch.nn.utils import weight_norm

# -----------------------------
# Config (both-hands setting)
# -----------------------------
TARGET_SEQ_LEN = 30
FEATURE_SIZE   = 189   # <-- both hands: keep/pad to 189 features
BATCH_SIZE     = 32
EPOCHS         = 20
FEATURES_DIR   = os.path.join("data", "features")
MODELS_DIR     = "models"
MODEL_PATH     = os.path.join(MODELS_DIR, "tcn_model.pth")
LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map.txt")

# -----------------------------
# Model (TCN)
# -----------------------------
class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size,
                                  stride=stride, padding=padding, dilation=dilation)),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size,
                                  stride=stride, padding=padding, dilation=dilation)),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNModel(nn.Module):
    def __init__(self, input_dim, num_classes, num_channels=[64, 64, 64], kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_c = input_dim if i == 0 else num_channels[i - 1]
            out_c = num_channels[i]
            layers += [TemporalBlock(in_c, out_c, kernel_size,
                                     stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size,
                                     dropout=dropout)]
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x):
        # x: (B, T, F)
        x = x.permute(0, 2, 1)  # (B, F, T)
        y = self.tcn(x)         # (B, C, T)
        y = y[:, :, -1]         # last time step -> (B, C)
        return self.fc(y)       # (B, num_classes)

# -----------------------------
# Utilities
# -----------------------------
def pad_truncate_seq(seq: np.ndarray,
                     target_len: int = TARGET_SEQ_LEN,
                     feature_size: int = FEATURE_SIZE) -> np.ndarray:
    """
    Ensure seq is 2D (T, F). Then:
      - pad/truncate time dimension to target_len
      - pad/truncate feature dimension to feature_size
    """
    if seq is None:
        return None

    arr = np.array(seq, dtype=np.float32)

    # Must be 2D: (T, F)
    if arr.ndim == 1:
        # Sometimes people accidentally save flattened arrays (T*F,)
        # Try to infer F; if impossible, reject sample
        if arr.size % feature_size == 0:
            T = arr.size // feature_size
            arr = arr.reshape(T, feature_size)
        else:
            # Unknown shape – reject
            return None
    elif arr.ndim != 2:
        return None

    T, F = arr.shape

    # Fix feature dimension first (pad/truncate to FEATURE_SIZE)
    if F < feature_size:
        pad_f = feature_size - F
        arr = np.concatenate([arr, np.zeros((T, pad_f), dtype=np.float32)], axis=1)
        F = feature_size
    elif F > feature_size:
        arr = arr[:, :feature_size]
        F = feature_size

    # Fix time dimension (pad/truncate to TARGET_SEQ_LEN)
    if T < target_len:
        pad_t = target_len - T
        arr = np.concatenate([arr, np.zeros((pad_t, F), dtype=np.float32)], axis=0)
    elif T > target_len:
        arr = arr[:target_len, :]

    return arr.astype(np.float32)

def load_fixed_features(features_dir: str) -> Tuple[List[torch.Tensor], List[str], List[str]]:
    """
    Load all .npy feature files, fix them to (TARGET_SEQ_LEN, FEATURE_SIZE).
    Returns:
      - sequences: List[Tensor] each (30, 189)
      - labels:    List[str]
      - skipped:   List[str] paths that were skipped due to corruption
    """
    sequences: List[torch.Tensor] = []
    labels: List[str] = []
    skipped: List[str] = []

    if not os.path.isdir(features_dir):
        raise FileNotFoundError(f"Features directory not found: {features_dir}")

    label_folders = [d for d in os.listdir(features_dir)
                     if os.path.isdir(os.path.join(features_dir, d))]
    label_folders.sort()

    print(f"Found {len(label_folders)} label folders in {features_dir}.")

    total_files = 0
    kept_files = 0

    for label in label_folders:
        folder = os.path.join(features_dir, label)
        npy_files = [f for f in os.listdir(folder) if f.endswith(".npy")]
        npy_files.sort()

        print(f"→ {label}: {len(npy_files)} files")
        for nf in npy_files:
            total_files += 1
            path = os.path.join(folder, nf)
            try:
                seq = np.load(path, allow_pickle=True)
                fixed = pad_truncate_seq(seq, TARGET_SEQ_LEN, FEATURE_SIZE)
                if fixed is None:
                    skipped.append(path)
                    continue
                tensor = torch.tensor(fixed, dtype=torch.float32)  # (30, 189)
                sequences.append(tensor)
                labels.append(label)
                kept_files += 1
            except Exception as e:
                skipped.append(path)
                continue

    print(f"\nLoaded {kept_files}/{total_files} files. Skipped {len(skipped)} corrupt/misaligned files.")
    if len(skipped) > 0:
        print("Example skipped path:", skipped[0])

    if kept_files == 0:
        raise ValueError("No valid feature files found after padding/truncation.")

    return sequences, labels, skipped

class SignDataset(Dataset):
    def __init__(self, tensors: List[torch.Tensor], labels: List[int]):
        assert len(tensors) == len(labels)
        self.tensors = tensors
        self.labels = labels

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        return self.tensors[idx], torch.tensor(self.labels[idx], dtype=torch.long)

# -----------------------------
# Training / Eval
# -----------------------------
def train(features_dir=FEATURES_DIR, epochs=EPOCHS, batch_size=BATCH_SIZE):
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1) Load & fix features
    X_tensors, y_labels_str, skipped = load_fixed_features(features_dir)

    # 2) Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_labels_str)

    # 3) Save label map (one label per line)
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        for cls in le.classes_:
            f.write(f"{cls}\n")
    print(f"Saved label map to {LABEL_MAP_PATH} with {len(le.classes_)} classes.")

    # 4) Train/val split
    indices = np.arange(len(X_tensors))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y_encoded
    )

    X_train = [X_tensors[i] for i in train_idx]
    y_train = [int(y_encoded[i]) for i in train_idx]
    X_val   = [X_tensors[i] for i in val_idx]
    y_val   = [int(y_encoded[i]) for i in val_idx]

    train_ds = SignDataset(X_train, y_train)
    val_ds   = SignDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 5) Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(le.classes_)
    model = TCNModel(input_dim=FEATURE_SIZE, num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 6) Train
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for X, y in train_loader:
            X = X.to(device)               # (B, 30, 189)
            y = y.to(device)               # (B,)
            optimizer.zero_grad()
            logits = model(X)              # (B, num_classes)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))

        # 7) Validate
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                logits = model(X)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds.tolist())
                all_labels.extend(y.numpy().tolist())

        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch:02d}/{epochs}  -  loss: {avg_loss:.4f}  val_acc: {val_acc*100:.2f}%")

    # 8) Save model
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

    # Also save a tiny config so predict code knows the expected dims
    with open(os.path.join(MODELS_DIR, "config.json"), "w", encoding="utf-8") as cf:
        json.dump({"target_seq_len": TARGET_SEQ_LEN, "feature_size": FEATURE_SIZE}, cf)

    return model, le

def predict_one(model: nn.Module, feature_np: np.ndarray) -> int:
    """
    Given a raw feature array (T, F) possibly with wrong dims,
    returns predicted class index.
    """
    fixed = pad_truncate_seq(feature_np, TARGET_SEQ_LEN, FEATURE_SIZE)
    if fixed is None:
        raise ValueError("Provided feature array is invalid and cannot be reshaped to (30, 189).")
    model.eval()
    with torch.no_grad():
        x = torch.tensor(fixed, dtype=torch.float32).unsqueeze(0)  # (1, 30, 189)
        logits = model(x)
        pred = torch.argmax(logits, dim=1).item()
    return pred

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    print(f"Training from features in: {FEATURES_DIR}")
    model, le = train(features_dir=FEATURES_DIR, epochs=EPOCHS, batch_size=BATCH_SIZE)

    # Optional quick sanity check on one file if you want:
    # test_path = "data/features/<SomeLabel>/<some_file>.npy"
    # if os.path.exists(test_path):
    #     arr = np.load(test_path, allow_pickle=True)
    #     cls_idx = predict_one(model, arr)
    #     print("Predicted class:", le.classes_[cls_idx])
