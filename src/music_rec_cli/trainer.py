import os

import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm  # для красивого прогресс-бара (pip install tqdm)

# 1. Загрузка метаданных
print("Загрузка метаданных...")
tracks = pd.read_csv(
    "/home/alexander-klepikov/projects/DATASETS/FMA_SMALL/fma_metadata/tracks.csv",
    index_col=0,
    header=[0, 1],
)
# Берем только треки из small и только те, у которых есть жанр
small = tracks[tracks[("set", "subset")] == "small"].copy()
small = small.dropna(subset=[("track", "genre_top")])

# Для эксперимента возьмем только 2 жанра, чтобы было быстрее (например, Rock и Jazz)
# В реальности вы возьмете все 8.


# 2. Функция извлечения признаков
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050, mono=True)

        # Считаем признаки
        # MFCC (13 коэффициентов) - тембр
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        # Спектральный центроид - "яркость" звука
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        # Хрома - гармония (12 полутонов)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)

        # Агрегируем по времени (берем среднее и стандартное отклонение)
        # Это превращает 2D массив в 1D вектор для логистической регрессии
        features = np.hstack(
            [
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.mean(spec_cent),
                np.std(spec_cent),
                np.mean(chroma, axis=1),
                np.std(chroma, axis=1),
            ]
        )
        return features
    except Exception as e:
        print(f"Ошибка с файлом {file_path}: {e}")
        return None


# 3. Сбор данных
if os.path.exists("X_features.npy") and os.path.exists("y_labels.npy"):
    print("Загружаем готовые признаки с диска...")
    X = np.load("X_features.npy")
    y = np.load("y_labels.npy")
    print(f"Загружено треков: {len(X)}")
else:
    X = []
    y_labels = []
    base_dir = "/home/alexander-klepikov/projects/DATASETS/FMA_SMALL/fma_small/"

    print("Извлечение признаков (это займет время)...")
    for track_id, row in tqdm(small.iterrows(), total=small.shape[0]):
        folder = f"{track_id:06d}"[:3]
        filename = f"{track_id:06d}.mp3"
        file_path = os.path.join(base_dir, folder, filename)

        if os.path.exists(file_path):
            features = extract_features(file_path)
            if features is not None:
                X.append(features)
                y_labels.append(row[("track", "genre_top")])

    X = np.array(X)
    y = np.array(y_labels)
    print(f"Успешно обработано треков: {len(X)}")

    # Сохраняем
    np.save("X_features.npy", X)
    np.save("y_labels.npy", y)

# 4. Подготовка к обучению
# Разделяем на train и test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Масштабирование признаков (КРИТИЧЕСКИ ВАЖНО для логистической регрессии)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Обучение Логистической регрессии
print("Обучение логистической регрессии...")
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_scaled, y_train)

# 6. Оценка
y_pred = clf.predict(X_test_scaled)
print(f"Точность (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
print("\nДетальный отчет:")
print(classification_report(y_test, y_pred))

from itertools import cycle

import matplotlib.pyplot as plt
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

# 1. Подготовка данных для мультикласса (One-vs-Rest)
# Получаем список всех уникальных жанров
classes = np.unique(y_train)
n_classes = len(classes)

# Бинаризуем тестовые метки: каждый класс превращается в отдельный бинарный массив
# Например: [Rock, Folk] -> [[1, 0], [0, 1]]
y_test_bin = label_binarize(y_test, classes=classes)

# Получаем вероятности предсказаний для каждого класса
y_score = clf.predict_proba(X_test_scaled)

# Настраиваем цвета для графиков
colors = cycle(
    ["aqua", "darkorange", "cornflowerblue", "green", "red", "purple", "brown", "pink"]
)

# ==========================================
# ГРАФИК 1: ROC-кривые (TPR vs FPR)
# ==========================================
plt.figure(figsize=(10, 8))
for i, color in zip(range(n_classes), colors):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], "k--", lw=2, label="Случайное угадывание")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (Частота ложноположительных)")
plt.ylabel("True Positive Rate (Частота истинноположительных)")
plt.title("ROC-кривые (One-vs-Rest) для 8 жанров")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================
# ГРАФИК 2: Precision-Recall кривые
# ==========================================
plt.figure(figsize=(10, 8))
colors = cycle(
    ["aqua", "darkorange", "cornflowerblue", "green", "red", "purple", "brown", "pink"]
)

for i, color in zip(range(n_classes), colors):
    precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
    avg_precision = average_precision_score(y_test_bin[:, i], y_score[:, i])
    plt.plot(
        recall,
        precision,
        color=color,
        lw=2,
        label=f"{classes[i]} (AP = {avg_precision:.2f})",
    )

plt.xlabel("Recall (Полнота)")
plt.ylabel("Precision (Точность)")
plt.title("Precision-Recall кривые (One-vs-Rest) для 8 жанров")
plt.legend(loc="lower left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
