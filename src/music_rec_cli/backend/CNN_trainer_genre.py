import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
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

BASE_SPECT_DIR = "spectrograms"
METADATA_PATH = (
    "/home/alexander-klepikov/projects/DATASETS/FMA_SMALL/fma_metadata/tracks.csv"
)


# ==========================================
# 2. КЛАССЫ (Доступны при импорте)
# ==========================================
class SpectrogramDataset(Dataset):
    def __init__(self, file_paths, labels, is_train=False):
        self.file_paths = file_paths
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        spec = np.load(self.file_paths[idx])
        spec = np.expand_dims(spec, axis=0)
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)

        # --- SPECAUGMENT (Только для тренировочной выборки) ---
        if self.is_train:
            # 1. Time Masking
            if np.random.rand() > 0.3:
                t = np.random.randint(0, spec.shape[2] - 40)
                spec[:, :, t : t + 40] = 0

            # 2. Frequency Masking
            if np.random.rand() > 0.3:
                f = np.random.randint(0, spec.shape[1] - 20)
                spec[:, f : f + 20, :] = 0

        label = self.labels[idx]
        return torch.tensor(spec, dtype=torch.float32), torch.tensor(
            label, dtype=torch.long
        )


class AudioCNN(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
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
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        x = self.pool4(self.relu(self.bn4(self.conv4(x))))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ==========================================
# 3. ВЫПОЛНЕНИЕ (Только при прямом запуске)
# ==========================================
if __name__ == "__main__":
    print(f"Используемое устройство: {DEVICE}")
    print("Загрузка метаданных...")

    tracks = pd.read_csv(METADATA_PATH, index_col=0, header=[0, 1])
    small = tracks[tracks[("set", "subset")] == "small"].copy()
    small = small.dropna(subset=[("track", "genre_top")])

    file_paths = []
    labels = []
    classes = sorted(small[("track", "genre_top")].unique())
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    for track_id, row in small.iterrows():
        folder = f"{track_id:06d}"[:3]
        filename = f"{track_id:06d}.npy"
        path = os.path.join(BASE_SPECT_DIR, folder, filename)

        if os.path.exists(path):
            file_paths.append(path)
            labels.append(class_to_idx[row[("track", "genre_top")]])

    print(f"Найдено спектрограмм: {len(file_paths)}")

    X_train, X_val, y_train, y_val = train_test_split(
        file_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")

    # Создание датасетов и загрузчиков
    train_dataset = SpectrogramDataset(X_train, y_train, is_train=True)
    val_dataset = SpectrogramDataset(X_val, y_val, is_train=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
    )

    # Инициализация модели
    model = AudioCNN(num_classes=len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # Цикл обучения
    best_val_acc = 0.0
    best_val_loss = float("inf")
    patience_counter = 0
    PATIENCE_LIMIT = 7
    best_model_path = "best_cnn_model.pth"

    for epoch in range(EPOCHS):
        # --- Обучение ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")
        for inputs, targets in train_bar:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()

            train_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100.0 * correct_train / total_train:.2f}%",
            )

        # --- Валидация ---
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

                _, predicted = outputs.max(1)
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        val_acc = accuracy_score(all_targets, all_preds)
        avg_val_loss = val_loss / len(val_loader)

        print(
            f"Epoch {epoch + 1}: Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        # Шаг планировщика
        scheduler.step(avg_val_loss)

        # --- EARLY STOPPING И СОХРАНЕНИЕ ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_model_path)
                print(f"  --> Сохранена лучшая модель (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  --> Нет улучшений ({patience_counter}/{PATIENCE_LIMIT})")
            if patience_counter >= PATIENCE_LIMIT:
                print(
                    "Early stopping: модель перестала улучшаться. Останавливаем обучение."
                )
                break

    # ==========================================
    # ФИНАЛЬНАЯ ОЦЕНКА
    # ==========================================
    print("\nЗагрузка лучшей модели для финального отчета...")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    print("\n" + "=" * 50)
    print("КЛАССИФИКАЦИОННЫЙ ОТЧЕТ (CNN + SpecAugment)")
    print("=" * 50)
    class_names = [classes[i] for i in range(len(classes))]
    print(classification_report(all_targets, all_preds, target_names=class_names))
