const API_BASE = ''; 
let allTracks = [];
let currentTrackId = null;
let isLoading = false;
let moodThreshold = 0.0;
let history = []; // История последних треков
const HISTORY_SIZE = 8; // Сколько треков помнить

function initVisualizer() {
    const vizContainer = document.getElementById('visualizer');
    if (!vizContainer) return;
    vizContainer.innerHTML = '';
    for(let i=0; i<12; i++) {
        let bar = document.createElement('div');
        bar.className = 'bar';
        bar.style.animationDelay = `${i * 0.1}s`;
        vizContainer.appendChild(bar);
    }
}

async function init() {
    try {
        const configRes = await fetch(`${API_BASE}/api/config`);
        const config = await configRes.json();
        moodThreshold = config.median_valence;

        const response = await fetch(`${API_BASE}/api/tracks`);
        allTracks = await response.json();
        renderSelectionList(allTracks);
        
        const searchInput = document.getElementById('search-input');
        if (searchInput) {
            searchInput.addEventListener('input', (e) => {
                const term = e.target.value.toLowerCase();
                const filtered = allTracks.filter(t => 
                    t.name.toLowerCase().includes(term) || 
                    t.genre.toLowerCase().includes(term)
                );
                renderSelectionList(filtered);
            });
        }
    } catch (e) {
        console.error(e);
        const grid = document.getElementById('track-grid');
        if(grid) grid.innerHTML = "<p>Ошибка подключения к серверу.</p>";
    }
}

function renderSelectionList(tracks) {
    const grid = document.getElementById('track-grid');
    if (!grid) return;
    grid.innerHTML = '';
    tracks.forEach(track => {
        const item = document.createElement('div');
        item.className = 'track-item';
        item.innerHTML = `<strong>${track.name}</strong><br><small style="color:#aaa">${track.genre}</small>`;
        item.onclick = () => startSession(track.id);
        grid.appendChild(item);
    });
}

function startSession(trackId) {
    document.getElementById('selection-screen').style.display = 'none';
    document.getElementById('player-view').style.display = 'flex';
    playTrack(trackId);
}

function getMoodText(valence) {
    if (valence < moodThreshold) return "😢 Спокойная и негативная";
    return "😊 Энергичная и позитивная";
}

function createCard(track, similarity = null, isCenter = false) {
    const card = document.createElement('div');
    card.className = 'rec-card';
    if (isCenter) card.classList.add('center-card');
    
    let scoreHtml = '';
    if (similarity !== null) {
        scoreHtml = `<div class="rec-score">${(similarity * 100).toFixed(0)}%</div>`;
    }

    let nextBadge = isCenter ? `<div class="next-badge">▶ ДАЛЕЕ</div>` : '';

    card.innerHTML = `
        ${nextBadge}
        <div class="rec-title">${track.name}</div>
        <div class="rec-genre">${track.genre}</div>
        <div class="rec-mood">${getMoodText(track.valence)}</div>
        ${scoreHtml}
    `;
    
    card.onclick = () => {
        if (!isLoading && track.id !== currentTrackId) playTrack(track.id);
    };
    return card;
}

async function playTrack(trackId) {
    if (isLoading) return;
    isLoading = true;
    
    // Добавляем трек в историю перед переключением
    if (currentTrackId) {
        history.push(currentTrackId);
        if (history.length > HISTORY_SIZE) history.shift();
    }
    
    currentTrackId = trackId;

    // Обновление UI плеера
    const player = document.getElementById('audio-player');
    const title = document.getElementById('current-title');
    const genre = document.getElementById('current-genre');
    const val = document.getElementById('current-val');
    const aro = document.getElementById('current-aro');

    const trackData = allTracks.find(t => t.id === trackId) || {};
    
    if (title) title.innerText = trackData.name || "Loading...";
    if (genre) genre.innerText = trackData.genre || "";
    if (val) val.innerText = trackData.valence ? trackData.valence.toFixed(2) : "-";
    if (aro) aro.innerText = trackData.arousal ? trackData.arousal.toFixed(2) : "-";

    if (player) {
        player.src = `${API_BASE}/audio/${trackId}`;
        player.onloadedmetadata = () => player.play();
        if (player.readyState >= 2) player.play();
    }

    // Фон
    const v = trackData.valence || 0;
    const a = trackData.arousal || 0;
    const normA = (a + 1) / 2;
    let gradient = "";

    if (v < moodThreshold) {
        const sadNorm = Math.max(0, (moodThreshold - v)); 
        const hue = 220 + (sadNorm * 40); 
        const lightness = 10 + (normA * 20); 
        gradient = `radial-gradient(circle at center, hsl(${hue}, 70%, ${lightness}%) 0%, #050510 90%)`;
    } else {
        const happyNorm = Math.min(1, (v - moodThreshold));
        const hue = 30 - (happyNorm * 20);
        const lightness = 20 + (normA * 25); 
        gradient = `radial-gradient(circle at center, hsl(${hue}, 90%, ${lightness}%) 0%, #1a0f05 90%)`;
    }
    document.body.style.background = gradient;

    // --- ЛОГИКА ЛЕНТЫ С ЗАЩИТОЙ ОТ ПОВТОРОВ ---
    try {
        const recs = await fetch(`${API_BASE}/api/recommendations/${trackId}`);
        let recData = await recs.json();
        
        // Фильтруем историю: убираем текущий трек и все треки из истории
        const excludedIds = new Set([...history, trackId]);
        recData = recData.filter(t => !excludedIds.has(t.id));
        
        // Если после фильтрации ничего не осталось (редко, но бывает), берем всё подряд
        if (recData.length === 0) {
             const allRecs = await fetch(`${API_BASE}/api/recommendations/${trackId}`);
             recData = await allRecs.json();
        }

        const container = document.getElementById('recommendations');
        container.innerHTML = '';

        if (recData.length > 0) {
            // Самая похожая рекомендация (будет в центре)
            const bestMatch = recData[0];
            
            // Остальные делим пополам
            const others = recData.slice(1);
            const midPoint = Math.floor(others.length / 2);
            
            const leftSide = others.slice(0, midPoint);
            const rightSide = others.slice(midPoint);

            leftSide.forEach(t => container.appendChild(createCard(t, t.similarity)));
            container.appendChild(createCard(bestMatch, bestMatch.similarity, true));
            rightSide.forEach(t => container.appendChild(createCard(t, t.similarity)));
        } else {
            container.innerHTML = '<div style="padding:20px; color:#aaa">Библиотека слишком мала для уникальных рекомендаций</div>';
        }

        setTimeout(() => {
            const wrapper = document.getElementById('scroll-wrapper');
            const centerCard = document.querySelector('.center-card');
            if (wrapper && centerCard) {
                const scrollLeft = centerCard.offsetLeft - (wrapper.clientWidth / 2) + (centerCard.clientWidth / 2);
                wrapper.scrollTo({ left: scrollLeft, behavior: 'smooth' });
            }
        }, 100);

    } catch (e) {
        console.error("Error getting recs", e);
    } finally {
        isLoading = false;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    initVisualizer();
    init();
    
    const player = document.getElementById('audio-player');
    if (player) {
        player.addEventListener('ended', () => {
            const centerCard = document.querySelector('.center-card');
            if (centerCard) {
                centerCard.click();
            }
        });
    }
});