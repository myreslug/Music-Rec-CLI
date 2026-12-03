import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

# Импортируем наши классы из трейнера
from music_rec_cli.backend.CNN_trainer_emotions import (
    BASE_SPECT_DIR,
    DEVICE,
    METADATA_PATH,
    AudioCNN,
    SpectrogramDataset,
)

if __name__ == "__main__":
    # 1. Загрузка данных (точно так же, как при обучении)
    tracks = pd.read_csv(METADATA_PATH, index_col=0)
    tracks.columns = tracks.columns.str.strip()
    valence_col = "valence_mean"
    arousal_col = "arousal_mean"

    file_paths = []
    targets_raw = []
    for track_id, row in tracks.iterrows():
        path = os.path.join(BASE_SPECT_DIR, f"{track_id}.npy")
        if os.path.exists(path):
            file_paths.append(path)
            targets_raw.append([row[valence_col], row[arousal_col]])

    targets_raw = np.array(targets_raw)

    # Тот же split и скалер, чтобы взять именно те же валидационные данные
    _, X_val, _, y_val_raw = train_test_split(
        file_paths, targets_raw, test_size=0.2, random_state=42
    )

    # Восстанавливаем скалер (обучаем на train, трансформируем val)
    _, _, y_train_raw, _ = train_test_split(
        file_paths, targets_raw, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    scaler.fit(y_train_raw)
    y_val = scaler.transform(y_val_raw).tolist()

    val_dataset = SpectrogramDataset(X_val, y_val, is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 2. Загрузка обученной модели
    print("Загрузка модели...")
    model = AudioCNN().to(DEVICE)
    model.load_state_dict(torch.load("best_cnn_emotions.pth", weights_only=True))
    model.eval()

    # 3. Получение предсказаний
    all_preds = []
    all_targets = []

    print("Генерация предсказаний...")
    with torch.no_grad():
        for inputs, targets_tensor in tqdm(val_loader):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)

            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(targets_tensor.numpy())

    # Переводим обратно в шкалу 1-9
    all_preds = scaler.inverse_transform(np.array(all_preds))
    all_targets = scaler.inverse_transform(np.array(all_targets))

    # 4. Визуализация (Scatter Plot)
    plt.figure(figsize=(12, 10))

    # Рисуем реальные значения (серые точки)
    plt.scatter(
        all_targets[:, 0],
        all_targets[:, 1],
        alpha=0.3,
        label="Реальные оценки",
        color="gray",
        s=25,
    )

    # Рисуем предсказания модели (цветные точки)
    plt.scatter(
        all_preds[:, 0],
        all_preds[:, 1],
        alpha=0.6,
        label="Предсказания CNN",
        color="dodgerblue",
        s=30,
    )

    # Добавляем крест (оси)
    plt.axhline(5, color="black", linestyle="--", linewidth=1.5)
    plt.axvline(5, color="black", linestyle="--", linewidth=1.5)

    # Подписываем квадранты
    plt.text(
        8,
        8,
        "Динамичное/Веселое\n(Happy)",
        ha="center",
        fontsize=14,
        color="green",
        weight="bold",
    )
    plt.text(
        2,
        8,
        "Агрессивное/Злое\n(Angry)",
        ha="center",
        fontsize=14,
        color="red",
        weight="bold",
    )
    plt.text(
        8,
        2,
        "Спокойное/Умиротворенное\n(Peaceful)",
        ha="center",
        fontsize=14,
        color="blue",
        weight="bold",
    )
    plt.text(
        2,
        2,
        "Грустное/Меланхоличное\n(Sad)",
        ha="center",
        fontsize=14,
        color="purple",
        weight="bold",
    )

    plt.xlim(1, 9)
    plt.ylim(1, 9)
    plt.xlabel("Valence (Валентность: Негативная ➡ Позитивная)", fontsize=14)
    plt.ylabel("Arousal (Возбуждение: Спокойная ➡ Энергичная)", fontsize=14)
    plt.title("Модель Рассела: Предсказание эмоций DEAM нейросетью", fontsize=16)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right", fontsize=12)

    plt.tight_layout()
    plt.show()
