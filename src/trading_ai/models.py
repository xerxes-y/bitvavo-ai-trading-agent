from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class MLShortModel:
    def __init__(self) -> None:
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1200,
                        class_weight="balanced",
                        C=0.8,
                        solver="lbfgs",
                    ),
                ),
            ]
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.pipeline.fit(x, y.astype(int))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(x)[:, 1]

    def save(self, path: str) -> None:
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str) -> "MLShortModel":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj


class TreeShortModel:
    def __init__(self) -> None:
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(x, y.astype(int))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1]

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str) -> "TreeShortModel":
        obj = cls()
        obj.model = joblib.load(path)
        return obj


def build_sequences(
    x: np.ndarray,
    y: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if seq_len <= 1:
        raise ValueError("seq_len must be > 1")

    seq_x = []
    seq_y = []
    row_ids = []

    for i in range(seq_len - 1, len(x)):
        yi = y[i]
        window = x[i - seq_len + 1 : i + 1]
        if np.isnan(yi) or np.isnan(window).any():
            continue
        seq_x.append(window)
        seq_y.append(yi)
        row_ids.append(i)

    if not seq_x:
        return (
            np.empty((0, seq_len, x.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.asarray(seq_x, dtype=np.float32),
        np.asarray(seq_y, dtype=np.float32),
        np.asarray(row_ids, dtype=np.int64),
    )


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.head(last).squeeze(-1)
        return logits


class TemporalCNNClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        channels: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_size, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(channels // 2),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, feat) -> (batch, feat, seq)
        x = x.transpose(1, 2)
        z = self.net(x)
        logits = self.head(z).squeeze(-1)
        return logits


def pick_torch_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class DeepTrainHistory:
    epoch: int
    train_loss: float
    val_loss: float


class DeepShortModel:
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        epochs: int = 25,
        batch_size: int = 128,
        patience: int = 5,
        device: Optional[str] = None,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = device or pick_torch_device()

        self.model = LSTMClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        ).to(self.device)

        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def _fit_scaler(self, x_train: np.ndarray) -> None:
        self.mean_ = np.mean(x_train, axis=(0, 1), keepdims=True)
        self.std_ = np.std(x_train, axis=(0, 1), keepdims=True) + 1e-8

    def _transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Deep model scaler is not fitted")
        return (x - self.mean_) / self.std_

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Iterable[DeepTrainHistory]:
        if len(x_train) == 0:
            raise ValueError("x_train is empty")

        self._fit_scaler(x_train)
        x_train_t = self._transform(x_train)
        x_val_t = self._transform(x_val) if x_val is not None and len(x_val) else None

        train_ds = SequenceDataset(x_train_t, y_train)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if x_val_t is not None and y_val is not None and len(x_val_t):
            val_ds = SequenceDataset(x_val_t, y_val)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        n_pos = max(float(np.sum(y_train == 1.0)), 1.0)
        n_neg = max(float(np.sum(y_train == 0.0)), 1.0)
        pos_weight = torch.tensor([n_neg / n_pos], device=self.device, dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_val_loss = float("inf")
        patience_left = self.patience
        history = []

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_losses = []

            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu().item()))

            train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
            val_loss = train_loss

            if val_loader is not None:
                self.model.eval()
                val_losses = []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device)
                        yb = yb.to(self.device)
                        logits = self.model(xb)
                        loss = criterion(logits, yb)
                        val_losses.append(float(loss.detach().cpu().item()))
                val_loss = float(np.mean(val_losses)) if val_losses else float("nan")

            history.append(DeepTrainHistory(epoch=epoch, train_loss=train_loss, val_loss=val_loss))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_left = self.patience
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.empty((0,), dtype=np.float32)

        x_t = self._transform(x)
        self.model.eval()

        outputs = []
        with torch.no_grad():
            for start in range(0, len(x_t), self.batch_size):
                chunk = torch.tensor(
                    x_t[start : start + self.batch_size],
                    dtype=torch.float32,
                    device=self.device,
                )
                logits = self.model(chunk)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                outputs.append(probs)

        return np.concatenate(outputs, axis=0)

    def predict_proba_mc(self, x: np.ndarray, n_samples: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """MC-dropout probability mean/std for uncertainty estimation."""
        if len(x) == 0:
            empty = np.empty((0,), dtype=np.float32)
            return empty, empty
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0")

        x_t = self._transform(x)
        all_samples = []

        for _ in range(n_samples):
            self.model.train()
            sample_outputs = []
            with torch.no_grad():
                for start in range(0, len(x_t), self.batch_size):
                    chunk = torch.tensor(
                        x_t[start : start + self.batch_size],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    logits = self.model(chunk)
                    probs = torch.sigmoid(logits).detach().cpu().numpy()
                    sample_outputs.append(probs)
            all_samples.append(np.concatenate(sample_outputs, axis=0))

        self.model.eval()

        stacked = np.stack(all_samples, axis=0)
        mean = np.mean(stacked, axis=0).astype(np.float32)
        std = np.std(stacked, axis=0).astype(np.float32)
        return mean, std

    def save(self, path: str) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Model is not fitted")

        payload = {
            "state_dict": self.model.state_dict(),
            "config": {
                "input_size": self.input_size,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "lr": self.lr,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "patience": self.patience,
            },
            "scaler": {
                "mean": self.mean_,
                "std": self.std_,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "DeepShortModel":
        # Checkpoint includes numpy scaler state, so we need full unpickling for
        # self-saved trusted artifacts (PyTorch 2.6 defaults weights_only=True).
        checkpoint = torch.load(
            path,
            map_location=device or pick_torch_device(),
            weights_only=False,
        )
        cfg = checkpoint["config"]

        obj = cls(
            input_size=cfg["input_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            patience=cfg["patience"],
            device=device or pick_torch_device(),
        )

        obj.model.load_state_dict(checkpoint["state_dict"])
        obj.mean_ = checkpoint["scaler"]["mean"]
        obj.std_ = checkpoint["scaler"]["std"]
        obj.model.eval()
        return obj


class DeepTemporalCNNModel:
    def __init__(
        self,
        input_size: int,
        channels: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        epochs: int = 25,
        batch_size: int = 128,
        patience: int = 5,
        device: Optional[str] = None,
    ) -> None:
        self.input_size = input_size
        self.channels = channels
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = device or pick_torch_device()

        self.model = TemporalCNNClassifier(
            input_size=input_size,
            channels=channels,
            dropout=dropout,
        ).to(self.device)

        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def _fit_scaler(self, x_train: np.ndarray) -> None:
        self.mean_ = np.mean(x_train, axis=(0, 1), keepdims=True)
        self.std_ = np.std(x_train, axis=(0, 1), keepdims=True) + 1e-8

    def _transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Temporal CNN scaler is not fitted")
        return (x - self.mean_) / self.std_

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Iterable[DeepTrainHistory]:
        if len(x_train) == 0:
            raise ValueError("x_train is empty")

        self._fit_scaler(x_train)
        x_train_t = self._transform(x_train)
        x_val_t = self._transform(x_val) if x_val is not None and len(x_val) else None

        train_ds = SequenceDataset(x_train_t, y_train)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if x_val_t is not None and y_val is not None and len(x_val_t):
            val_ds = SequenceDataset(x_val_t, y_val)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        n_pos = max(float(np.sum(y_train == 1.0)), 1.0)
        n_neg = max(float(np.sum(y_train == 0.0)), 1.0)
        pos_weight = torch.tensor([n_neg / n_pos], device=self.device, dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_val_loss = float("inf")
        patience_left = self.patience
        history = []

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_losses = []
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu().item()))

            train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
            val_loss = train_loss

            if val_loader is not None:
                self.model.eval()
                val_losses = []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device)
                        yb = yb.to(self.device)
                        logits = self.model(xb)
                        loss = criterion(logits, yb)
                        val_losses.append(float(loss.detach().cpu().item()))
                val_loss = float(np.mean(val_losses)) if val_losses else float("nan")

            history.append(DeepTrainHistory(epoch=epoch, train_loss=train_loss, val_loss=val_loss))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_left = self.patience
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.empty((0,), dtype=np.float32)

        x_t = self._transform(x)
        self.model.eval()

        outputs = []
        with torch.no_grad():
            for start in range(0, len(x_t), self.batch_size):
                chunk = torch.tensor(
                    x_t[start : start + self.batch_size],
                    dtype=torch.float32,
                    device=self.device,
                )
                logits = self.model(chunk)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                outputs.append(probs)

        return np.concatenate(outputs, axis=0)

    def predict_proba_mc(self, x: np.ndarray, n_samples: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        if len(x) == 0:
            empty = np.empty((0,), dtype=np.float32)
            return empty, empty
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0")

        x_t = self._transform(x)
        all_samples = []
        for _ in range(n_samples):
            self.model.train()
            sample_outputs = []
            with torch.no_grad():
                for start in range(0, len(x_t), self.batch_size):
                    chunk = torch.tensor(
                        x_t[start : start + self.batch_size],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    logits = self.model(chunk)
                    probs = torch.sigmoid(logits).detach().cpu().numpy()
                    sample_outputs.append(probs)
            all_samples.append(np.concatenate(sample_outputs, axis=0))

        self.model.eval()

        stacked = np.stack(all_samples, axis=0)
        mean = np.mean(stacked, axis=0).astype(np.float32)
        std = np.std(stacked, axis=0).astype(np.float32)
        return mean, std

    def save(self, path: str) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Temporal CNN model is not fitted")

        payload = {
            "state_dict": self.model.state_dict(),
            "config": {
                "input_size": self.input_size,
                "channels": self.channels,
                "dropout": self.dropout,
                "lr": self.lr,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "patience": self.patience,
            },
            "scaler": {
                "mean": self.mean_,
                "std": self.std_,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "DeepTemporalCNNModel":
        checkpoint = torch.load(
            path,
            map_location=device or pick_torch_device(),
            weights_only=False,
        )
        cfg = checkpoint["config"]

        obj = cls(
            input_size=cfg["input_size"],
            channels=cfg["channels"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            patience=cfg["patience"],
            device=device or pick_torch_device(),
        )

        obj.model.load_state_dict(checkpoint["state_dict"])
        obj.mean_ = checkpoint["scaler"]["mean"]
        obj.std_ = checkpoint["scaler"]["std"]
        obj.model.eval()
        return obj
