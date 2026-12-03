import os

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# 1. Загрузка метаданных
print("Загрузка метаданных...")
tracks = pd.read_csv(
    "/home/alexander-klepikov/projects/DATASETS/FMA_SMALL/fma_metadata/tracks.csv",
    index_col=0,
    header=[0, 1],
)
small = tracks[tracks[("set", "subset")] == "small"].copy()
small = small.dropna(subset=[("track", "genre_top")])

base_audio_dir = "/home/alexander-klepikov/projects/DATASETS/FMA_SMALL/fma_small/"
base_out_dir = "spectrograms/"  # Папка, куда сохраним спектрограммы

# Параметры для спектрограмм (стандарт для CNN)
SR = 22050
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048
TARGET_FRAMES = 1280  # Фиксированная ширина (примерно 30 секунд)


def get_spectrogram(file_path):
    try:
        # Загружаем аудио (ffmpeg для MP3)
        y, sr = librosa.load(file_path, sr=SR, mono=True)

        # Защита от пустых/битых файлов
        if len(y) == 0 or np.max(np.abs(y)) < 1e-4:
            return None

        # 1. Считаем Mel-спектрограмму
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
        )

        # 2. Переводим в логарифмическую шкалу (децибелы)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # 3. Приводим к фиксированному размеру по времени (TARGET_FRAMES)
        # Если трек короче - добавим нули (тишину) в конце, если длиннее - обрежем
        if mel_db.shape[1] < TARGET_FRAMES:
            pad_width = TARGET_FRAMES - mel_db.shape[1]
            mel_db = np.pad(
                mel_db, ((0, 0), (0, pad_width)), mode="constant", constant_values=-80.0
            )
        else:
            mel_db = mel_db[:, :TARGET_FRAMES]

        return mel_db.astype(np.float32)  # float32 для экономии памяти
    except Exception:
        return None


# 2. Создание папок и цикл обработки
print("Создание Mel-спектрограмм...")
for track_id, row in tqdm(small.iterrows(), total=small.shape[0]):
    folder = f"{track_id:06d}"[:3]
    filename = f"{track_id:06d}.mp3"
    file_path = os.path.join(base_audio_dir, folder, filename)

    # Формируем путь для сохранения: spectrograms/000/000002.npy
    out_folder = os.path.join(base_out_dir, folder)
    out_path = os.path.join(out_folder, f"{track_id:06d}.npy")

    # Если файл уже сохранен, пропускаем (чтобы можно было прерывать и продолжать)
    if os.path.exists(out_path):
        continue

    if os.path.exists(file_path):
        spec = get_spectrogram(file_path)
        if spec is not None:
            os.makedirs(out_folder, exist_ok=True)
            np.save(out_path, spec)

print("Готово! Все спектрограммы сохранены в папку 'spectrograms/'.")
