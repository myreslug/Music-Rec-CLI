import os
import pickle
import warnings
from pathlib import Path
import librosa
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from music_rec_cli.backend.CNN_trainer_emotions import AudioCNN as EmotionCNN
from music_rec_cli.backend.CNN_trainer_genre import AudioCNN as GenreCNN
import uvicorn

warnings.filterwarnings("ignore")

# --- КОНФИГУРАЦИЯ ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MUSIC_DIR = "/home/alexander-klepikov/projects/MUSIC/" 
CACHE_DIR = os.path.join(MUSIC_DIR, "ai_flow_cache")
CACHE_FILE = os.path.join(CACHE_DIR, "library_index.pkl")

GENRE_CLASSES = [
    "Electronic", "Experimental", "Folk", "Hip-Hop", 
    "Instrumental", "International", "Pop", "Rock",
]

app = FastAPI()

genre_model = None
emotion_model = None
track_index = {}
median_valence = 0.0 # Глобальная переменная для порога

def audio_to_spectrogram(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050, mono=True, duration=30, offset=25)
        if len(y) == 0: return None
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        if mel_db.shape[1] < 1280:
            mel_db = np.pad(mel_db, ((0, 0), (0, 1280 - mel_db.shape[1])), constant_values=-80.0)
        else:
            mel_db = mel_db[:, :1280]
        spec = np.expand_dims(mel_db, axis=0)
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)
        return torch.tensor(spec, dtype=torch.float32).unsqueeze(0)
    except Exception as e:
        print(f"Ошибка чтения {os.path.basename(file_path)}: {e}")
        return None

def load_models():
    global genre_model, emotion_model
    print("Загрузка нейросетей...")
    genre_model = GenreCNN(num_classes=8).to(DEVICE)
    genre_model.load_state_dict(torch.load("cnn_model_genre.pth", weights_only=True, map_location=DEVICE))
    genre_model.eval()
    
    emotion_model = EmotionCNN().to(DEVICE)
    emotion_model.load_state_dict(torch.load("best_cnn_emotions.pth", weights_only=True, map_location=DEVICE))
    emotion_model.eval()

def update_index_if_needed():
    global track_index, median_valence
    
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    need_update = False
    if not os.path.exists(CACHE_FILE):
        need_update = True
    else:
        cache_mtime = os.path.getmtime(CACHE_FILE)
        for file_path in Path(MUSIC_DIR).rglob("*.mp3"):
            if os.path.getmtime(str(file_path)) > cache_mtime:
                need_update = True
                break
                
    if need_update:
        print("Обновляем индекс...")
        mp3_files = list(Path(MUSIC_DIR).rglob("*.mp3"))
        new_index = {}
        valences = []
        
        for file_path in mp3_files:
            spec = audio_to_spectrogram(str(file_path))
            if spec is None: continue
            spec = spec.to(DEVICE)
            with torch.no_grad():
                genre_probs = torch.softmax(genre_model(spec), dim=1).cpu().numpy()[0]
                valence, arousal = emotion_model(spec).cpu().numpy()[0]
            
            feature_vector = np.concatenate([genre_probs, [valence * 2, arousal * 2]])
            rel_path = os.path.relpath(str(file_path), MUSIC_DIR)
            new_index[rel_path] = {
                "genre": GENRE_CLASSES[np.argmax(genre_probs)],
                "valence": float(valence),
                "arousal": float(arousal),
                "vector": feature_vector.tolist(),
                "filename": os.path.basename(str(file_path))
            }
            valences.append(float(valence))
            
        track_index = new_index
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(track_index, f)
        
        # Вычисляем медиану
        if valences:
            median_valence = float(np.median(valences))
            print(f"Индекс обновлен. Треков: {len(track_index)}. Медиана Valence: {median_valence:.2f}")
    else:
        print("Загрузка кэша...")
        with open(CACHE_FILE, "rb") as f:
            track_index = pickle.load(f)
        
        # Вычисляем медиану по загруженному кэшу
        valences = [data["valence"] for data in track_index.values()]
        if valences:
            median_valence = float(np.median(valences))
            print(f"Готово! Треков: {len(track_index)}. Медиана Valence: {median_valence:.2f}")

@app.on_event("startup")
def startup_event():
    load_models()
    update_index_if_needed()

@app.get("/", response_class=HTMLResponse)
def read_root():
    html_path = "src/music_rec_cli/frontend/index.html"
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse(content="<h1>Frontend files not found.</h1>", status_code=404)

@app.get("/style.css")
def get_css():
    css_path = "src/music_rec_cli/frontend/style.css"
    if os.path.exists(css_path):
        return FileResponse(css_path, media_type="text/css")
    return HTMLResponse(content="CSS not found", status_code=404)

@app.get("/script.js")
def get_js():
    js_path = "src/music_rec_cli/frontend/script.js"
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript")
    return HTMLResponse(content="JS not found", status_code=404)

@app.get("/api/tracks")
def get_all_tracks():
    tracks = []
    for path, data in track_index.items():
        tracks.append({
            "id": path,
            "name": data["filename"],
            "genre": data["genre"],
            "valence": data["valence"],
            "arousal": data["arousal"]
        })
    return tracks

@app.get("/api/config")
def get_config():
    return {"median_valence": median_valence}

@app.get("/api/recommendations/{track_id}")
def get_recommendations(track_id: str):
    if track_id not in track_index:
        raise HTTPException(status_code=404, detail="Track not found")
    
    seed_vec = np.array(track_index[track_id]["vector"])
    recommendations = []
    
    for path, data in track_index.items():
        if path == track_id: continue
        target_vec = np.array(data["vector"])
        
        dot_product = np.dot(seed_vec, target_vec)
        norm_seed = np.linalg.norm(seed_vec)
        norm_target = np.linalg.norm(target_vec)
        similarity = dot_product / (norm_seed * norm_target + 1e-8)
        
        recommendations.append({
            "id": path,
            "name": data["filename"],
            "genre": data["genre"],
            "valence": data["valence"],
            "arousal": data["arousal"],
            "similarity": float(similarity)
        })
        
    recommendations.sort(key=lambda x: x["similarity"], reverse=True)
    return recommendations[:30]

@app.get("/audio/{track_id:path}")
def serve_audio(track_id: str):
    full_path = os.path.join(MUSIC_DIR, track_id)
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    def iterfile():
        with open(full_path, mode="rb") as file_like:
            yield from file_like
            
    return StreamingResponse(iterfile(), media_type="audio/mpeg")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)