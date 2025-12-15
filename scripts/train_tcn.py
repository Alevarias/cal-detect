# Disclaimer: Used outisde assistance, because I had issues with implementing the TCN structure. 

import os
import csv
import math
from typing import List, Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Constants
DATA_DIR = os.path.join('data')
DERIVED_CSV = os.path.join(DATA_DIR, 'derived_dataset.csv')
ANNOT_CSV = os.path.join(DATA_DIR, 'cal_rep_annotated.csv')

EXERCISE_TO_ID = {'pushup': 0, 'squat': 1, 'lunge': 2}
VALIDITY_TO_ID = {'validrep': 0, 'partialrep': 1, 'badform': 2}

DERIVED_FEATURES = [
    'elbow_angle_left', 'elbow_angle_right', 'elbow_angle_mirrored',
    'knee_angle_left', 'knee_angle_right', 'knee_angle_mirrored',
    'hip_angle_deg', 'torso_angle_deg',
    'elbow_angle_left_velocity', 'elbow_angle_right_velocity',
    'knee_angle_left_velocity', 'knee_angle_right_velocity',
    'hip_angle_velocity', 'torso_angle_velocity',
]

class RepWindowDataset(Dataset):
    def __init__(self, derived_csv: str, annot_csv: str, seq_len: int):
        self.seq_len = seq_len
        # Load derived per video
        self.by_video: Dict[str, List[Tuple[int, np.ndarray]]] = {}
        with open(derived_csv, 'r', newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            # Map feature indices
            feature_idx = [header.index(feat) for feat in DERIVED_FEATURES]
            for row in reader:
                vid = row[0]
                frame = int(row[1])
                feats = np.array([float(row[i]) for i in feature_idx], dtype=np.float32)
                self.by_video.setdefault(vid, []).append((frame, feats))
        # Sort frames per video
        for vid in self.by_video:
            self.by_video[vid].sort(key=lambda x: x[0])
        # Load annotations and create windows
        self.samples: List[Tuple[np.ndarray, int, int]] = []
        with open(annot_csv, 'r', newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            # Expect: video_id, exercise, validity, start_frame, end_frame
            for row in reader:
                if not row:
                    continue
                vid, ex, val, s, e = row[0], row[1], row[2], int(row[3]), int(row[4])
                if vid not in self.by_video:
                    continue
                # Collect frames in [s, e]
                frames = self.by_video[vid]
                seg = [feats for (frm, feats) in frames if s <= frm <= e]
                if len(seg) < 1:
                    continue
                # Uniformly sample or pad to seq_len
                seq = self._to_fixed_length(np.stack(seg), self.seq_len)
                # Per-window z-score
                seq = self._zscore(seq)
                self.samples.append((seq, EXERCISE_TO_ID.get(ex, -1), VALIDITY_TO_ID.get(val, -1)))
        # Filter invalid labels
        self.samples = [s for s in self.samples if s[1] >= 0 and s[2] >= 0]

    def _to_fixed_length(self, arr: np.ndarray, L: int) -> np.ndarray:
        T, F = arr.shape
        if T == L:
            return arr
        if T > L:
            # downsample uniformly
            idx = np.linspace(0, T-1, L).astype(int)
            return arr[idx]
        # pad by repeating last frame
        pad = np.repeat(arr[-1][None, :], L - T, axis=0)
        return np.concatenate([arr, pad], axis=0)

    def _zscore(self, arr: np.ndarray) -> np.ndarray:
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, keepdims=True)
        sd[sd < 1e-6] = 1.0
        return (arr - mu) / sd

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, ex, val = self.samples[idx]
        # Return as (C, T) for temporal convs: features are channels
        seq_t = torch.from_numpy(seq).float().transpose(0, 1)  # (F, T)
        return seq_t, torch.tensor(ex, dtype=torch.long), torch.tensor(val, dtype=torch.long)


class TCNModel(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, layers: int = 3, kernel_size: int = 3):
        super().__init__()
        self.layers = nn.ModuleList()
        self.residuals = nn.ModuleList()
        ch_in = in_channels
        for i in range(layers):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            block = nn.Sequential(
                nn.Conv1d(ch_in, hidden, kernel_size, padding=padding, dilation=dilation),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Conv1d(hidden, hidden, kernel_size, padding=padding, dilation=dilation),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
            )
            self.layers.append(block)
            self.residuals.append(nn.Conv1d(ch_in, hidden, 1) if ch_in != hidden else nn.Identity())
            ch_in = hidden
        self.pool = nn.AdaptiveAvgPool1d(1)

        # The two output heads
        self.head_ex = nn.Sequential(nn.Flatten(), nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 3))
        self.head_val = nn.Sequential(nn.Flatten(), nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, x):
        h = x
        for block, down in zip(self.layers, self.residuals):
            out = block(h)
            res = down(h)
            min_len = min(out.shape[-1], res.shape[-1])
            out = out[..., :min_len]
            res = res[..., :min_len]
            h = out + res
        h = self.pool(h)  # (B, C, 1)
        ex_logits = self.head_ex(h)
        val_logits = self.head_val(h)
        return ex_logits, val_logits


def train(train_dl, val_dl, device, lr: float, epochs: int, patience: int, min_delta: float):
    model = TCNModel(in_channels=len(DERIVED_FEATURES), hidden=64, layers=3, kernel_size=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    epochs_no_improve = 0
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', patience=2, factor=0.5)
    best_path = os.path.join('models', 'tcn_dualhead_best.pt')
    final_path = os.path.join('models', 'tcn_dualhead.pt')

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for seq, ex, val in train_dl:
            seq = seq.to(device)
            ex = ex.to(device)
            val = val.to(device)
            opt.zero_grad()
            ex_logits, val_logits = model(seq)
            loss = loss_fn(ex_logits, ex) + loss_fn(val_logits, val)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        avg_loss = total_loss / max(1, len(train_dl))

        # Validation
        model.eval()
        ex_correct = 0; val_correct = 0; count = 0
        val_total_loss = 0.0
        with torch.no_grad():
            for seq, ex, val in val_dl:
                seq = seq.to(device)
                ex = ex.to(device)
                val = val.to(device)
                ex_logits, val_logits = model(seq)
                batch_val_loss = loss_fn(ex_logits, ex) + loss_fn(val_logits, val)
                val_total_loss += float(batch_val_loss.item())
                ex_pred = ex_logits.argmax(dim=1)
                val_pred = val_logits.argmax(dim=1)
                ex_correct += int((ex_pred == ex).sum().item())
                val_correct += int((val_pred == val).sum().item())
                count += ex.shape[0]
        val_loss = val_total_loss / max(1, len(val_dl))
        print(f"Epoch {epoch+1}/{epochs} | train_loss={avg_loss:.4f} | val_loss={val_loss:.4f} | ex_acc={ex_correct/count:.3f} | val_acc={val_correct/count:.3f}")

        scheduler.step(val_loss)

        if val_loss + min_delta < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}. Best val_loss={best_val_loss:.4f}")
                break

    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), final_path)
    print('Model saved to models/tcn_dualhead.pt')
    return best_path


def test(test_dl, model_path, device):
    model = TCNModel(in_channels=len(DERIVED_FEATURES), hidden=64, layers=3, kernel_size=3).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"Warning: {model_path} not found. Using uninitialized weights.")
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    ex_correct = 0; val_correct = 0; count = 0
    total_loss = 0.0
    
    # Collect all predictions and labels for per-class breakdown
    all_ex_preds = []
    all_ex_labels = []
    all_val_preds = []
    all_val_labels = []
    
    with torch.no_grad():
        for seq, ex, val in test_dl:
            seq = seq.to(device)
            ex = ex.to(device)
            val = val.to(device)
            ex_logits, val_logits = model(seq)
            batch_loss = loss_fn(ex_logits, ex) + loss_fn(val_logits, val)
            total_loss += float(batch_loss.item())
            ex_pred = ex_logits.argmax(dim=1)
            val_pred = val_logits.argmax(dim=1)
            ex_correct += int((ex_pred == ex).sum().item())
            val_correct += int((val_pred == val).sum().item())
            count += ex.shape[0]
            
            all_ex_preds.extend(ex_pred.cpu().numpy())
            all_ex_labels.extend(ex.cpu().numpy())
            all_val_preds.extend(val_pred.cpu().numpy())
            all_val_labels.extend(val.cpu().numpy())
    
    test_loss = total_loss / max(1, len(test_dl))
    print(f"Test | loss={test_loss:.4f} | ex_acc={ex_correct/count:.3f} | val_acc={val_correct/count:.3f}")
    
    # Per-class accuracy for exercise
    print()
    print("=== Exercise Classification Breakdown ===")
    ex_names = ['pushup', 'squat', 'lunge']
    for i, name in enumerate(ex_names):
        mask = np.array(all_ex_labels) == i
        if mask.sum() > 0:
            acc = (np.array(all_ex_preds)[mask] == i).sum() / mask.sum()
            print(f"{name}: {acc:.3f} ({mask.sum()} samples)")
    
    # Per-class accuracy for validity
    print()
    print("=== Validity Classification Breakdown ===")
    val_names = ['validrep', 'partialrep', 'badform']
    for i, name in enumerate(val_names):
        mask = np.array(all_val_labels) == i
        if mask.sum() > 0:
            acc = (np.array(all_val_preds)[mask] == i).sum() / mask.sum()
            print(f"{name}: {acc:.3f} ({mask.sum()} samples)")


def main():
    # Training Configurations
    seq_len = 64
    batch_size = 32
    epochs = 30
    lr = 1e-3
    patience = 3
    min_delta = 1e-4

    ds = RepWindowDataset(DERIVED_CSV, ANNOT_CSV, seq_len=seq_len)
    if len(ds) == 0:
        print('No samples found... uh oh')
        return

    n_total = len(ds)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val
    train_ds, val_ds, test_ds = torch.utils.data.random_split(ds, [n_train, n_val, n_test])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)
    test_dl = DataLoader(test_ds, batch_size=batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    best_path = train(train_dl, val_dl, device, lr=lr, epochs=epochs, patience=patience, min_delta=min_delta)

    test(test_dl, best_path, device)


if __name__ == '__main__':
    main()
