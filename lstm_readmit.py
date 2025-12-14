"""
lstm_readmit.py

LSTM-based time-series classifier for patient readmission risk (or Risk Category)
using vitals time-series + static features.

Usage:
    python lstm_readmit.py
"""

import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# ----------------- CONFIG -----------------
CSV_PATH = "patient_vitals.csv"   # <-- your CSV file path
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
L_WINDOW = 24                     # number of timesteps per window
STRIDE = 1
BATCH_SIZE = 128
EPOCHS = 25
LR = 1e-3
SEED = 42
TARGET_COL = "Risk Category"

np.random.seed(SEED)
torch.manual_seed(SEED)

# --------------- COLUMNS ------------------
STATIC_COLS = ["Age", "Gender", "Weight (kg)", "Height (m)", "Derived_BMI"]
TIME_COLS = [
    "Heart Rate", "Respiratory Rate", "Body Temperature",
    "Oxygen Saturation", "Systolic Blood Pressure", "Diastolic Blood Pressure",
    "Derived_HRV", "Derived_Pulse_Pressure", "Derived_MAP"
]
# dt feature will be appended automatically as "dt_hours"

# -------------- HELPERS / LOAD -------------
def ensure_timestamp(df, col="Timestamp"):
    df[col] = pd.to_datetime(df[col])
    return df

print("Loading data...")
df = pd.read_csv(CSV_PATH)
df = ensure_timestamp(df, "Timestamp")
df = df.sort_values(["Patient ID", "Timestamp"]).reset_index(drop=True)

# Handle Gender if it's not numeric
if "Gender" in df.columns and not np.issubdtype(df["Gender"].dtype, np.number):
    gen_le = LabelEncoder()
    df["Gender"] = gen_le.fit_transform(df["Gender"].astype(str))

# compute dt (hours) between consecutive readings per patient
df["dt_hours"] = df.groupby("Patient ID")["Timestamp"].diff().dt.total_seconds().div(3600).fillna(0.0)

# basic imputation: forward-fill per patient then global median
df[TIME_COLS] = df.groupby("Patient ID")[TIME_COLS].apply(lambda g: g.fillna(method="ffill"))
for c in TIME_COLS:
    if df[c].isna().any():
        df[c].fillna(df[c].median(), inplace=True)

df[STATIC_COLS] = df[STATIC_COLS].fillna(df[STATIC_COLS].median())

# ---------------- WINDOWING ----------------
print("Creating sliding windows...")
samples = []  # (patient_id, x_time (L,feat), static (feat,), target_raw)
patients = df["Patient ID"].unique()
for pid in patients:
    g = df[df["Patient ID"] == pid].reset_index(drop=True)
    n = len(g)
    if n < L_WINDOW:
        continue
    for start in range(0, n - L_WINDOW + 1, STRIDE):
        end = start + L_WINDOW
        window = g.iloc[start:end]
        x_time = window[TIME_COLS + ["dt_hours"]].values.astype(np.float32)  # L x ft
        static = window.iloc[-1][STATIC_COLS].values.astype(np.float32)      # last static snapshot
        y = window.iloc[-1][TARGET_COL]
        samples.append((pid, x_time, static, y))

if len(samples) == 0:
    raise RuntimeError("No windows created. Check L_WINDOW and dataset sizes.")

print(f"Total windows created: {len(samples)}")

# ---------- ENCODE TARGET & SPLIT -----------
le = LabelEncoder()
y_raw = [s[3] for s in samples]
y_enc = le.fit_transform(y_raw)
num_classes = len(le.classes_)
print("Classes:", le.classes_)

sample_df = pd.DataFrame({
    "patient": [s[0] for s in samples],
    "idx": range(len(samples)),
    "y_raw": y_raw,
    "y_enc": y_enc
})

train_patients, temp_patients = train_test_split(
    sample_df["patient"].unique(), test_size=0.2, random_state=SEED
)
val_patients, test_patients = train_test_split(
    temp_patients, test_size=0.5, random_state=SEED
)

def idxs_for_patients(p_list):
    return sample_df[sample_df["patient"].isin(p_list)]["idx"].tolist()

train_idx = idxs_for_patients(train_patients)
val_idx = idxs_for_patients(val_patients)
test_idx = idxs_for_patients(test_patients)

print(f"Train windows: {len(train_idx)}, Val windows: {len(val_idx)}, Test windows: {len(test_idx)}")

# ---------- SCALERS fit on training only -----------
print("Fitting scalers...")
# Concatenate all time steps from training windows
train_time_concat = np.concatenate([samples[i][1] for i in train_idx], axis=0)  # (N_timesteps, feat)
time_scaler = StandardScaler().fit(train_time_concat)
static_scaler = StandardScaler().fit(np.vstack([samples[i][2] for i in train_idx]))

# --------------- DATASET --------------------
class VitalsWindowDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sidx = self.indices[idx]
        pid, x_time, static, y_raw = samples[sidx]
        # scale
        x_scaled = time_scaler.transform(x_time)  # L x feat
        static_scaled = static_scaler.transform(static.reshape(1, -1)).squeeze(0)
        y = int(le.transform([y_raw])[0])
        return {
            "x": torch.tensor(x_scaled, dtype=torch.float32),
            "static": torch.tensor(static_scaled, dtype=torch.float32),
            "y": torch.tensor(y, dtype=torch.long)
        }

train_loader = DataLoader(VitalsWindowDataset(train_idx), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(VitalsWindowDataset(val_idx), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(VitalsWindowDataset(test_idx), batch_size=BATCH_SIZE, shuffle=False)

# --------------- MODEL (LSTM) ---------------------
class LSTMReadmit(nn.Module):
    def __init__(self, input_size, static_size, hidden_size=128, num_layers=2,
                 num_classes=3, dropout=0.2, bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional
        )
        lstm_out_size = hidden_size * (2 if bidirectional else 1)

        self.static_fc = nn.Sequential(
            nn.Linear(static_size, static_size),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_size + static_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_seq, static):
        # x_seq: (B, L, input_size)
        out, _ = self.lstm(x_seq)          # out: (B, L, hidden)
        last = out[:, -1, :]               # final timestep
        static_feat = self.static_fc(static)
        cat = torch.cat([last, static_feat], dim=1)
        logits = self.classifier(cat)
        return logits

input_size = len(TIME_COLS) + 1  # +1 for dt_hours
static_size = len(STATIC_COLS)
model = LSTMReadmit(
    input_size=input_size,
    static_size=static_size,
    hidden_size=128,
    num_layers=2,
    num_classes=num_classes,
    dropout=0.2,
    bidirectional=False
).to(DEVICE)

# --------------- LOSS / OPT -----------------
# compute class weights from train labels
train_labels_raw = [samples[i][3] for i in train_idx]
train_labels_enc = le.transform(train_labels_raw)
class_counts = np.bincount(train_labels_enc, minlength=num_classes)
class_weights = (class_counts.sum() / (class_counts + 1e-12)) / num_classes
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, factor=0.5, patience=3, verbose=True
)

# --------------- TRAIN / EVAL ---------------
def train_epoch():
    model.train()
    total_loss = 0.0
    for batch in train_loader:
        x = batch["x"].to(DEVICE)
        s = batch["static"].to(DEVICE)
        y = batch["y"].to(DEVICE)

        logits = model(x, s)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
    return total_loss / len(train_loader.dataset)

def eval_loader(loader):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(DEVICE)
            s = batch["static"].to(DEVICE)
            y = batch["y"].to(DEVICE)

            logits = model(x, s)
            pred = logits.argmax(dim=1).cpu().numpy()

            ys.extend(y.cpu().numpy())
            preds.extend(pred)
    return np.array(ys), np.array(preds)

best_val_f1 = 0.0
save_path = "best_lstm_readmit.pth"

print("Starting training (LSTM)...")
for epoch in range(1, EPOCHS + 1):
    train_loss = train_epoch()
    val_y, val_pred = eval_loader(val_loader)
    val_f1 = f1_score(val_y, val_pred, average="macro")
    print(f"[LSTM] Epoch {epoch} | train_loss: {train_loss:.4f} | val_f1: {val_f1:.4f}")
    print(classification_report(val_y, val_pred, target_names=le.classes_, zero_division=0))

    scheduler.step(1.0 - val_f1)

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save({
            "model_state": model.state_dict(),
            "time_scaler": time_scaler,
            "static_scaler": static_scaler,
            "label_encoder": le
        }, save_path)
        print("Saved best LSTM model.")

# --------------- TEST EVAL -------------------
print("Loading best LSTM model and evaluating on test set...")
ckpt = torch.load(save_path, map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])

test_y, test_pred = eval_loader(test_loader)
print("FINAL TEST REPORT (LSTM)")
print(classification_report(test_y, test_pred, target_names=le.classes_, zero_division=0))
print("Done.")