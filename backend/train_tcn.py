import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from model_tcn import TCNModel


# Dataset class
class SignLanguageDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_features_from_features_folder(features_dir):
    X = []
    y = []

    label_folders = [f for f in os.listdir(features_dir) if os.path.isdir(os.path.join(features_dir, f))]
    print(f"\nFound {len(label_folders)} label folders.")

    for label in label_folders:
        label_folder_path = os.path.join(features_dir, label)
        npy_files = [f for f in os.listdir(label_folder_path) if f.endswith('.npy')]
        print(f"→ {label}: {len(npy_files)} .npy files")

        if len(npy_files) == 0:
            print(f"⚠️  Skipping {label} (no .npy files)")
            continue

        for file in npy_files:
            file_path = os.path.join(label_folder_path, file)
            features = np.load(file_path)
            X.append(features)
            y.append(label)

    print(f"\n✅ Loaded {len(X)} samples from {len(set(y))} classes\n")
    return np.array(X), np.array(y)



def main():
    features_dir = 'data/features'  # <-- Make sure this matches your actual folder structure
    print(f"Loading features from {features_dir} ...")
    X, y = load_features_from_features_folder(features_dir)

    if len(X) == 0:
        raise ValueError("No feature samples found.")

    print(f"Loaded {len(X)} samples from {len(set(y))} labels")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Save label_map.txt (one label per line)
    os.makedirs('models', exist_ok=True)
    with open('models/label_map.txt', 'w') as f:
        for label in le.classes_:
            f.write(f"{label}\n")

    # Check feature shape
    print(f"Sample feature shape: {X[0].shape}")
    if len(X[0].shape) == 1:
        sequence_length = 30
        feature_dim = int(X.shape[1] / sequence_length)
        X = X.reshape(-1, sequence_length, feature_dim)
    else:
        sequence_length, feature_dim = X[0].shape

    print(f"Sequence length: {sequence_length}, Feature dim: {feature_dim}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    # DataLoader setup
    train_loader = DataLoader(SignLanguageDataset(X_train, y_train), batch_size=32, shuffle=True)
    test_loader = DataLoader(SignLanguageDataset(X_test, y_test), batch_size=32)

    # Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(np.unique(y_encoded))  # should be 44
    model = TCNModel(input_dim=feature_dim, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(20):
        model.train()
        total_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            output = model(x_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/20 - Loss: {total_loss / len(train_loader):.4f}")

    # Evaluation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            output = model(x_batch)
            preds = torch.argmax(output, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {acc * 100:.2f}%")

    # Save model
    torch.save(model.state_dict(), "models/tcn_model.pth")
    print("✅ Model saved to models/tcn_model.pth")
    print("✅ Label map saved to models/label_map.txt")


if __name__ == "__main__":
    main()
