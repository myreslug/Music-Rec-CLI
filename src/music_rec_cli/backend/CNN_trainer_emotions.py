import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ==========================================
# 1. НАСТРОЙКИ (Доступны при импорте)
# ==========================================
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_SPECT_DIR = "spectrograms_emotions"
METADATA_PATH = "/home/alexander-klepikov/projects/DATASETS/DEAM/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv"


# ==========================================
# 2. КЛАССЫ (Доступны при импорте)
# ==========================================
class SpectrogramDataset(Dataset):
    def __init__(self, file_paths, targets, is_train=False):
        self.file_paths = file_paths
        self.targets = targets
        self.is_train = is_train

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        spec = np.load(self.file_paths[idx])
        spec = np.expand_dims(spec, axis=0)
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)

        if self.is_train:
            if np.random.rand() > 0.3:
                t = np.random.randint(0, spec.shape[2] - 40)
                spec[:, :, t : t + 40] = 0
            if np.random.rand() > 0.3:
                f = np.random.randint(0, spec.shape[1] - 20)
                spec[:, f : f + 20, :] = 0

        target = self.targets[idx]
        return torch.tensor(spec, dtype=torch.float32), torch.tensor(
            target, dtype=torch.float32
        )


class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Сверточная база (извлекает общие признаки)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        # --- ДВЕ ОТДЕЛЬНЫЕ ГОЛОВЫ ---
        self.fc_valence = nn.Linear(256, 1)  # Отвечает за Valence
        self.fc_arousal = nn.Linear(256, 1)  # Отвечает за Arousal

    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        x = self.pool4(self.relu(self.bn4(self.conv4(x))))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)

        # Каждая голова выдает по одному числу
        valence_out = self.fc_valence(x)
        arousal_out = self.fc_arousal(x)

        # Склеиваем их обратно в вектор (batch, 2), чтобы не менять остальной код
        return torch.cat((valence_out, arousal_out), dim=1)


# ==========================================
# 3. ВЫПОЛНЕНИЕ (Только при прямом запуске)
# ==========================================
if __name__ == "__main__":
    print(f"Используемое устройство: {DEVICE}")
    print("Загрузка метаданных...")

    tracks = pd.read_csv(METADATA_PATH, index_col=0)
    tracks.columns = tracks.columns.str.strip()

    valence_col = next(
        (c for c in tracks.columns if "valence" in c.lower() and "mean" in c.lower()),
        None,
    )
    arousal_col = next(
        (c for c in tracks.columns if "arousal" in c.lower() and "mean" in c.lower()),
        None,
    )

    file_paths = []
    targets_raw = []

    for track_id, row in tracks.iterrows():
        path = os.path.join(BASE_SPECT_DIR, f"{track_id}.npy")
        if os.path.exists(path):
            file_paths.append(path)
            targets_raw.append([row[valence_col], row[arousal_col]])

    print(f"Найдено спектрограмм: {len(file_paths)}")
    targets_raw = np.array(targets_raw)

    # Сначала разделяем данные, чтобы избежать Data Leakage
    X_train, X_val, y_train_raw, y_val_raw = train_test_split(
        file_paths, targets_raw, test_size=0.2, random_state=42
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")

    # Нормализация (StandardScaler): fit ТОЛЬКО на train!
    scaler = StandardScaler()
    y_train = scaler.fit_transform(y_train_raw).tolist()
    y_val = scaler.transform(y_val_raw).tolist()

    # Инициализация датасетов и загрузчиков
    train_dataset = SpectrogramDataset(X_train, y_train, is_train=True)
    val_dataset = SpectrogramDataset(X_val, y_val, is_train=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
    )

    # Инициализация модели
    model = AudioCNN().to(DEVICE)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # Цикл обучения
    best_val_loss = float("inf")
    patience_counter = 0
    PATIENCE_LIMIT = 7
    best_model_path = "best_cnn_emotions.pth"

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")
        for inputs, targets_batch in train_bar:
            inputs, targets_batch = inputs.to(DEVICE), targets_batch.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_bar.set_postfix(loss=f"{loss.item():.5f}")

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets_batch in val_loader:
                inputs, targets_batch = inputs.to(DEVICE), targets_batch.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets_batch)
                val_loss += loss.item()

                all_preds.extend(outputs.cpu().numpy())
                all_targets.extend(targets_batch.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)

        # Переводим предсказания и таргеты обратно в шкалу 1-9 для метрик
        preds_real = scaler.inverse_transform(np.array(all_preds))
        targets_real = scaler.inverse_transform(np.array(all_targets))

        rmse = np.sqrt(mean_squared_error(targets_real, preds_real))
        mae = mean_absolute_error(targets_real, preds_real)

        print(
            f"Epoch {epoch + 1}: Val Loss: {avg_val_loss:.5f}, RMSE: {rmse:.3f}, MAE: {mae:.3f}"
        )

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> Сохранена лучшая модель (Val Loss: {avg_val_loss:.5f})")
        else:
            patience_counter += 1
            print(f"  --> Нет улучшений ({patience_counter}/{PATIENCE_LIMIT})")
            if patience_counter >= PATIENCE_LIMIT:
                print("Early stopping!")
                break

    print(f"\nОбучение завершено. Лучшая модель сохранена в {best_model_path}")
