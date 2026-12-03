import os
import pickle
import sys
import warnings
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm import tqdm

from music_rec_cli.backend.CNN_trainer_emotions import AudioCNN as EmotionCNN
from music_rec_cli.backend.CNN_trainer_genre import AudioCNN as GenreCNN

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GENRE_CLASSES = [
    "Electronic",
    "Experimental",
    "Folk",
    "Hip-Hop",
    "Instrumental",
    "International",
    "Pop",
    "Rock",
]


def audio_to_spectrogram(file_path):
    try:
        # Читаем без ffmpeg (через soundfile)
        y, sr = librosa.load(file_path, sr=22050, mono=True, duration=30, offset=45)
        if len(y) == 0:
            return None

        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        if mel_db.shape[1] < 1280:
            mel_db = np.pad(
                mel_db, ((0, 0), (0, 1280 - mel_db.shape[1])), constant_values=-80.0
            )
        else:
            mel_db = mel_db[:, :1280]

        spec = np.expand_dims(mel_db, axis=0)
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)
        return torch.tensor(spec, dtype=torch.float32).unsqueeze(0)
    except Exception as e:
        # Печатаем ошибку, чтобы не было "молчаливых" пропусков
        print(f"Ошибка чтения {os.path.basename(file_path)}: {e}")
        return None


def load_models():
    print("Загрузка нейросетей...")
    genre_model = GenreCNN(num_classes=8).to(DEVICE)
    # Проверьте, что файл называется именно так, как вы его сохранили!
    genre_model.load_state_dict(torch.load("cnn_model_genre.pth", weights_only=True))
    genre_model.eval()

    emotion_model = EmotionCNN().to(DEVICE)
    emotion_model.load_state_dict(
        torch.load("best_cnn_emotions.pth", weights_only=True)
    )
    emotion_model.eval()

    return genre_model, emotion_model


def build_or_load_index(
    music_dir, genre_model, emotion_model, cache_file="library_index.pkl"
):
    if os.path.exists(cache_file):
        print(f"Загрузка кэша из {cache_file}...")
        with open(cache_file, "rb") as f:
            index = pickle.load(f)
            if len(index) > 0:
                return index
            else:
                print("Кэш пустой, пересоздаем...")

    print(f"Индексация новой библиотеки {music_dir}... (это займет время)")
    mp3_files = list(Path(music_dir).rglob("*.mp3"))
    index = {}

    for file_path in tqdm(mp3_files):
        spec = audio_to_spectrogram(str(file_path))
        if spec is None:
            continue

        spec = spec.to(DEVICE)
        with torch.no_grad():
            genre_probs = torch.softmax(genre_model(spec), dim=1).cpu().numpy()[0]
            valence, arousal = emotion_model(spec).cpu().numpy()[0]

        feature_vector = np.concatenate([genre_probs, [valence * 2, arousal * 2]])

        index[str(file_path)] = {
            "genre": GENRE_CLASSES[np.argmax(genre_probs)],
            "valence": valence,
            "arousal": arousal,
            "vector": feature_vector,
        }

    with open(cache_file, "wb") as f:
        pickle.dump(index, f)
    print(f"Индексация завершена. Обработано треков: {len(index)}")
    return index


def get_recommendations(seed_path, index, top_k=5):
    if seed_path not in index:
        return []

    seed_vec = index[seed_path]["vector"]
    recommendations = []

    for path, data in index.items():
        if path == seed_path:
            continue

        dot_product = np.dot(seed_vec, data["vector"])
        norm_seed = np.linalg.norm(seed_vec)
        norm_target = np.linalg.norm(data["vector"])
        similarity = dot_product / (norm_seed * norm_target + 1e-8)

        recommendations.append((path, similarity, data))

    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:top_k]


def main():
    if len(sys.argv) != 2:
        print("Использование: python main.py <путь_к_папке_с_музыкой>")
        return

    music_dir = sys.argv[1]
    if not os.path.isdir(music_dir):
        print("Папка не найдена!")
        return

    genre_model, emotion_model = load_models()
    index = build_or_load_index(music_dir, genre_model, emotion_model)

    available_tracks = list(index.keys())
    if len(available_tracks) < 2:
        print("Недостаточно треков в индексе. Проверьте ошибки чтения выше.")
        return

    print("\nДоступные треки:")
    for i, path in enumerate(available_tracks[:10]):
        print(f"[{i}] {os.path.basename(path)}")
    print("...")

    try:
        choice = int(input("\nВыберите номер трека для старта: "))
        seed_track = available_tracks[choice]
    except (ValueError, IndexError):
        print("Неверный выбор.")
        return

    seed_data = index[seed_track]
    print(f"\nВыбран трек: {os.path.basename(seed_track)}")
    print(f"🎵 Жанр: {seed_data['genre']}")
    print(
        f"🧠 Настроение: Valence {seed_data['valence']:.2f}, Arousal {seed_data['arousal']:.2f}"
    )

    recs = get_recommendations(seed_track, index, top_k=5)

    print("\n🎶 Рекомендательная дорожка:")
    for i, (path, score, data) in enumerate(recs):
        print(
            f"{i + 1}. {os.path.basename(path)} | Жанр: {data['genre']}, Val: {data['valence']:.2f}, Aro: {data['arousal']:.2f} | Сходство: {score:.3f}"
        )


if __name__ == "__main__":
    main()
