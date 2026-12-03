import os

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# 1. Загрузка метаданных
print("Загрузка метаданных DEAM...")
# Читаем CSV. Первый столбец (song_id) делаем индексом. Header обычный (одна строка).
csv_path = "/home/alexander-klepikov/projects/DATASETS/DEAM/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv"
tracks = pd.read_csv(csv_path, index_col=0)

# Проверяем, какие колонки есть (обычно это valence_mean и arousal_mean)
print("Доступные колонки:", tracks.columns.tolist())

base_audio_dir = "/home/alexander-klepikov/projects/DATASETS/DEAM/MEMD_audio/"
base_out_dir = "spectrograms_emotions/"

# Параметры для спектрограмм
SR = 22050
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048
TARGET_FRAMES = 1280  # ~30 секунд


def get_spectrogram(file_path):
    try:
        # ОБЯЗАТЕЛЬНО backend='ffmpeg' для вашей системы!
        y, sr = librosa.load(file_path, sr=SR, mono=True)

        if len(y) == 0 or np.max(np.abs(y)) < 1e-4:
            return None

        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # Обрезаем или дополняем до TARGET_FRAMES
        if mel_db.shape[1] < TARGET_FRAMES:
            pad_width = TARGET_FRAMES - mel_db.shape[1]
            mel_db = np.pad(
                mel_db, ((0, 0), (0, pad_width)), mode="constant", constant_values=-80.0
            )
        else:
            mel_db = mel_db[:, :TARGET_FRAMES]

        return mel_db.astype(np.float32)
    except Exception:
        return None


# 2. Создание спектрограмм
print("Создание Mel-спектрограмм для DEAM...")
os.makedirs(base_out_dir, exist_ok=True)

for track_id in tqdm(tracks.index, total=len(tracks)):
    filename = f"{track_id}.mp3"
    file_path = os.path.join(base_audio_dir, filename)
    out_path = os.path.join(base_out_dir, f"{track_id}.npy")

    if os.path.exists(out_path):
        continue

    if os.path.exists(file_path):
        spec = get_spectrogram(file_path)
        if spec is not None:
            np.save(out_path, spec)

print("Готово! Все спектрограммы сохранены в папку 'spectrograms_emotions/'.")
