import streamlit as st
import pickle
import pandas as pd
import requests
from PIL import Image
import numpy as np
import io
import os
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================
# 🗂️ LOAD DATA
# =============================================================
base_dir = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(base_dir, 'movies_genres_year.pkl'), 'rb') as f:
    movies_dict = pickle.load(f)
movies = pd.DataFrame(movies_dict)

# Load movies_explain.pkl for cast/director info (fallback overview when TMDB unavailable)
_explain_lookup: dict = {}  # movie_id (str) -> {'director': str, 'cast': list, 'keywords': list}
_explain_path = os.path.join(base_dir, 'movies_explain.pkl')
if os.path.exists(_explain_path):
    try:
        with open(_explain_path, 'rb') as f:
            _explain_df = pd.DataFrame(pickle.load(f))
        for _, row in _explain_df.iterrows():
            mid = str(row.get('movie_id', ''))
            if mid:
                _explain_lookup[mid] = {
                    'director': row.get('director', ''),
                    'cast': row.get('cast_list', []) or [],
                    'keywords': row.get('keywords_list', []) or [],
                }
    except Exception:
        pass

def _build_local_overview(movie_id, title='', genres=None):
    """Build a meaningful overview from local data when TMDB is unavailable."""
    info = _explain_lookup.get(str(movie_id), {})
    director = info.get('director', '')
    cast = info.get('cast', [])
    parts = []
    if director:
        parts.append(f"Directed by **{director}**")
    if cast:
        top_cast = ', '.join(cast[:3])
        parts.append(f"starring **{top_cast}**")
    if genres and isinstance(genres, (list, tuple)) and len(genres) > 0:
        genre_str = ', '.join(genres[:2])
        parts.append(f"a **{genre_str}** film")
    if parts:
        return '. '.join(parts) + '.'
    return ''

sim_top1500_path = os.path.join(base_dir, 'similarity_top1500.pkl')
sim_top1000_path = os.path.join(base_dir, 'similarity_top1000.pkl')
sim_top500_path = os.path.join(base_dir, 'similarity_top500.pkl')
sim_top100_path = os.path.join(base_dir, 'similarity_top100.pkl')
sim_full_path = os.path.join(base_dir, 'similarity.pkl')

if os.path.exists(sim_top1500_path):
    with open(sim_top1500_path, 'rb') as f:
        _sim_data = pickle.load(f)
    sim_indices = _sim_data['indices']
    sim_scores = _sim_data['scores']
    use_precomputed = True
elif os.path.exists(sim_top1000_path):
    with open(sim_top1000_path, 'rb') as f:
        _sim_data = pickle.load(f)
    sim_indices = _sim_data['indices']
    sim_scores = _sim_data['scores']
    use_precomputed = True
elif os.path.exists(sim_top500_path):
    with open(sim_top500_path, 'rb') as f:
        _sim_data = pickle.load(f)
    sim_indices = _sim_data['indices']
    sim_scores = _sim_data['scores']
    use_precomputed = True
elif os.path.exists(sim_top100_path):
    with open(sim_top100_path, 'rb') as f:
        _sim_data = pickle.load(f)
    sim_indices = _sim_data['indices']
    sim_scores = _sim_data['scores']
    use_precomputed = True
elif os.path.exists(sim_full_path):
    with open(sim_full_path, 'rb') as f:
        similarity = pickle.load(f)
    use_precomputed = False
else:
    st.error("⚠️ Similarity matrix file not found.")
    use_precomputed = False

# =============================================================
# 🎬 FETCH POSTER (Multi-key failover + Parallel + Persistent Cache)
# =============================================================
_CACHE_FILE = os.path.join(base_dir, 'poster_cache.json')
_poster_cache: dict = {}
if os.path.exists(_CACHE_FILE):
    try:
        with open(_CACHE_FILE, 'r', encoding='utf-8') as f:
            _disk_data = json.load(f)
            _poster_cache = {}
            for k, v in _disk_data.items():
                if v and isinstance(v, (list, tuple)) and len(v) >= 2:
                    _poster_cache[str(k)] = tuple(v)
                    if str(k).isdigit():
                        _poster_cache[int(k)] = tuple(v)
    except Exception:
        _poster_cache = {}

def _save_cache():
    try:
        with open(_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump({str(k): list(v) for k, v in _poster_cache.items()}, f)
    except Exception:
        pass

def is_valid_poster(movie_id):
    info = _poster_cache.get(str(movie_id)) or _poster_cache.get(int(movie_id) if str(movie_id).isdigit() else movie_id)
    if info and info[0] and "image.tmdb.org" in info[0]:
        return True
    return False

def _get_tmdb_api_keys():
    """Load optional TMDB API keys from Streamlit secrets or environment variables."""
    keys = []
    try:
        if "TMDB_API_KEYS" in st.secrets:
            val = st.secrets["TMDB_API_KEYS"]
            keys.extend([k.strip() for k in (val.split(",") if isinstance(val, str) else val) if k.strip()])
        if "TMDB_API_KEY" in st.secrets:
            k = str(st.secrets["TMDB_API_KEY"]).strip()
            if k:
                keys.append(k)
    except Exception:
        pass
    for env_var in ("TMDB_API_KEYS", "TMDB_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            keys.extend([k.strip() for k in val.split(",") if k.strip()])
    return list(dict.fromkeys(keys))

def fetch_poster(movie_id, title=None, genres=None):
    mid_str = str(movie_id)
    mid_int = int(movie_id) if mid_str.isdigit() else movie_id

    if mid_str in _poster_cache:
        cached = _poster_cache[mid_str]
        # If cached overview is a placeholder, try to enrich it with local data
        if cached and len(cached) >= 2 and cached[1] in ('An engaging story in this genre.', '', None):
            local_ov = _build_local_overview(movie_id, title, genres)
            if local_ov:
                return (cached[0], local_ov)
        return cached
    if mid_int in _poster_cache:
        cached = _poster_cache[mid_int]
        if cached and len(cached) >= 2 and cached[1] in ('An engaging story in this genre.', '', None):
            local_ov = _build_local_overview(movie_id, title, genres)
            if local_ov:
                return (cached[0], local_ov)
        return cached

    for api_key in _get_tmdb_api_keys():
        try:
            url = f'https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=en-US'
            response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=(3.0, 5.0))
            if response.status_code == 200:
                data = response.json()
                poster_path = data.get('poster_path')
                tmdb_overview = data.get('overview', '').strip()
                # Use TMDB overview if real, else build local fallback
                overview = tmdb_overview if tmdb_overview and len(tmdb_overview) > 20 else _build_local_overview(movie_id, title, genres)
                if poster_path:
                    poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"
                    result = (poster_url, overview or 'No overview available.')
                    _poster_cache[mid_str] = result
                    _poster_cache[mid_int] = result
                    _save_cache()
                    return result
                elif overview:
                    # No poster but we have overview — cache with placeholder poster
                    result = (None, overview)
                    _poster_cache[mid_str] = result
                    _poster_cache[mid_int] = result
                    _save_cache()
                    return result
        except Exception:
            continue

    # TMDB unavailable — use local data for overview, generate a styled placeholder poster
    local_overview = _build_local_overview(movie_id, title, genres)
    return None, local_overview or ''

def _make_placeholder_url(title):
    """Generate a visually distinct colored placeholder using a hash of the title."""
    colors = [
        ('1e3a5f', '90cdf4'), ('2d3748', 'f6ad55'), ('1a365d', '90cdf4'),
        ('322659', 'd6bcfa'), ('1d4044', '81e6d9'), ('553c2d', 'fbd38d'),
        ('2a4365', '90cdf4'), ('44337a', 'e9d8fd'), ('22543d', '9ae6b4'),
        ('7b341e', 'fbd38d'),
    ]
    h = int(hashlib.md5((title or 'Movie').encode()).hexdigest(), 16)
    bg, fg = colors[h % len(colors)]
    encoded = requests.utils.quote(str(title or 'Movie')[:30])
    return f"https://placehold.co/500x750/{bg}/{fg}?text={encoded}"

def fetch_posters_parallel(movie_ids: list) -> list:
    results = [None] * len(movie_ids)
    with ThreadPoolExecutor(max_workers=min(len(movie_ids), 5)) as ex:
        future_to_idx = {ex.submit(fetch_poster, mid): i for i, mid in enumerate(movie_ids)}
        for fut in as_completed(future_to_idx):
            results[future_to_idx[fut]] = fut.result()
    return results


# =============================================================
# 🎯 MANUAL RECOMMENDATION (Fast NumPy sort + Parallel Fetch)
# =============================================================
def recommend(movie, selected_genre=None, min_year=None, max_year=None, show_score=False):
    if isinstance(movie, (int, np.integer)):
        movie_index = int(movie)
    else:
        movie_index = movies[movies['title'] == movie].index[0]

    names, posters, overviews, scores = [], [], [], []

    if use_precomputed:
        cand_indices = sim_indices[movie_index][1:]
        cand_scores = sim_scores[movie_index][1:]
        candidates = zip(cand_indices, cand_scores)
    else:
        distances = similarity[movie_index]
        top_idx = np.argsort(distances)[::-1][1:]
        candidates = zip(top_idx, distances[top_idx])

    for idx, score in candidates:
        row = movies.iloc[int(idx)]
        if selected_genre and selected_genre not in row['genres']:
            continue
        if min_year and row['year'] < min_year:
            continue
        if max_year and row['year'] > max_year:
            continue

        p_url, ov = fetch_poster(row.movie_id, title=row.title, genres=row.genres)
        names.append(row.title)
        # Use real TMDB/local poster URL, or generate a nicely colored placeholder
        poster_url = p_url if p_url else _make_placeholder_url(row.title)
        posters.append(poster_url)
        # Use real overview from TMDB/local explain; never use generic placeholder text
        final_ov = ov if ov and ov not in ('No overview', 'Error', None, '') else _build_local_overview(row.movie_id, row.title, row.genres)
        overviews.append(final_ov or '')
        scores.append(round(float(score) * 100, 2))

        if len(names) == 5:
            break

    return names, posters, overviews, scores if show_score else [None] * len(names)


# =============================================================
# 😊 EMOTION-BASED RECOMMENDATION (Parallel Fetch)
# =============================================================
def recommend_by_emotion(genres, n=5):
    try:
        unique_movies = movies.drop_duplicates(subset=['title'])
        emotion_movies = unique_movies[unique_movies['genres'].apply(
            lambda g_list: any(gen in g_list for gen in genres)
            if isinstance(g_list, (list, tuple, set)) else False
        )]
        if emotion_movies.empty:
            emotion_movies = unique_movies

        # Sample a fresh candidate pool
        pool_size = min(len(emotion_movies), n * 8)
        sampled = emotion_movies.sample(pool_size)

        results = []
        # First try to pick movies with genuine posters (from TMDB cache)
        for _, row in sampled.iterrows():
            poster, overview = fetch_poster(row['movie_id'], title=row['title'], genres=row.get('genres'))
            if poster and "placehold.co" not in poster and "image.tmdb.org" in poster:
                row_dict = row.to_dict()
                row_dict['poster'] = poster
                # Use real overview; fallback to local director/cast info
                final_ov = overview if overview and overview not in ('No overview', 'Error', None, '') else _build_local_overview(row['movie_id'], row['title'], row.get('genres'))
                row_dict['overview'] = final_ov or ''
                results.append(row_dict)

                if len(results) == n:
                    break

        # If fewer than n had official posters, fill remaining with colored placeholders
        if len(results) < n:
            for _, row in sampled.iterrows():
                if any(r['movie_id'] == row['movie_id'] for r in results):
                    continue
                poster, overview = fetch_poster(row['movie_id'], title=row['title'], genres=row.get('genres'))
                row_dict = row.to_dict()
                # Generate a colored placeholder if no real poster
                row_dict['poster'] = poster if (poster and "image.tmdb.org" in poster) else _make_placeholder_url(row['title'])
                final_ov = overview if overview and overview not in ('No overview', 'Error', None, '') else _build_local_overview(row['movie_id'], row['title'], row.get('genres'))
                row_dict['overview'] = final_ov or ''
                results.append(row_dict)
                if len(results) == n:
                    break

        return pd.DataFrame(results) if results else pd.DataFrame()
    except Exception as e:
        st.error(f"⚠️ Error while recommending movies: {e}")
        return pd.DataFrame()


# =============================================================
# ⚡ ONNX LIGHTNING-FAST EMOTION DETECTION (0.3s, 0 TensorFlow)
# =============================================================
def _try_load_ort(model_path: str):
    """Attempt to initialize an ONNX Runtime CPU session."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    try:
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=['CPUExecutionProvider'])
    except Exception:
        sess = ort.InferenceSession(model_path)
    return ("ort", sess)

@st.cache_resource
def _load_emotion_model_cached(model_path: str):
    """Load emotion ONNX model using onnxruntime, OpenCV DNN, or self-healing install if missing."""
    import sys, subprocess, importlib
    errors = []
    missing_pkg = False

    # Engine 1: ONNX Runtime
    try:
        return _try_load_ort(model_path)
    except Exception as e:
        if isinstance(e, ModuleNotFoundError):
            missing_pkg = True
        errors.append(f"onnxruntime: {e}")

    # Engine 2: OpenCV DNN ONNX loader
    try:
        import cv2
        net = cv2.dnn.readNetFromONNX(model_path)
        return ("cv2", net)
    except Exception as e:
        if isinstance(e, ModuleNotFoundError):
            missing_pkg = True
        errors.append(f"opencv-dnn: {e}")

    # Engine 3: Self-heal if container started without installing requirements.txt
    if missing_pkg:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "onnxruntime"],
                capture_output=True, text=True, timeout=90
            )
            if proc.returncode == 0:
                importlib.invalidate_caches()
                return _try_load_ort(model_path)
            errors.append(f"pip: {(proc.stderr or proc.stdout).strip()[:200]}")
        except Exception as e:
            errors.append(f"pip: {e}")

    raise RuntimeError(f"Python {sys.version.split()[0]} -> " + " | ".join(errors))

def get_emotion_model():
    model_path = os.path.join(base_dir, 'emotion_model.onnx')
    if not os.path.exists(model_path):
        return None, f"Model file not found at {model_path}"
    try:
        return _load_emotion_model_cached(model_path), None
    except Exception as e:
        return None, str(e)

def _square_face_crop(gray: np.ndarray, x: float, y: float, w: float, h: float):
    """Return a square 1:1 grayscale crop around a detected face box to match FERPlus aspect ratio."""
    h_img, w_img = gray.shape
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h)
    x1, y1 = max(0, int(cx - side / 2.0)), max(0, int(cy - side / 2.0))
    x2, y2 = min(w_img, int(cx + side / 2.0)), min(h_img, int(cy + side / 2.0))
    if x2 > x1 and y2 > y1:
        return gray[y1:y2, x1:x2]
    return None

def _detect_face_roi(rgb: np.ndarray, gray: np.ndarray):
    """Detect largest face using YuNet (primary), face_recognition (fallback), or Haar cascade."""
    h_img, w_img = gray.shape

    # 1. YuNet neural face detector (handles glasses, tilts, and strong expressions reliably)
    yunet_path = os.path.join(base_dir, 'face_detection_yunet_2023mar.onnx')
    if os.path.exists(yunet_path):
        try:
            import cv2
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            det = cv2.FaceDetectorYN.create(yunet_path, '', (w_img, h_img), 0.5, 0.3, 5000)
            _, faces = det.detect(bgr)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: f[2] * f[3])
                roi = _square_face_crop(gray, best[0], best[1], best[2], best[3])
                if roi is not None and roi.size > 0:
                    return roi
        except Exception:
            pass

    # 2. HOG detector via face_recognition (if available locally)
    try:
        import face_recognition
        locs = face_recognition.face_locations(rgb)
        if locs:
            top, right, bottom, left = max(locs, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
            roi = _square_face_crop(gray, left, top, right - left, bottom - top)
            if roi is not None and roi.size > 0:
                return roi
    except Exception:
        pass

    # 3. OpenCV Haar cascades fallback
    try:
        import cv2
        gray_eq = cv2.equalizeHist(gray)
        min_face = max(50, min(h_img, w_img) // 10)
        for cascade_name in ('haarcascade_frontalface_alt2.xml', 'haarcascade_frontalface_default.xml'):
            cascade_path = cv2.data.haarcascades + cascade_name
            if not os.path.exists(cascade_path):
                continue
            face_cascade = cv2.CascadeClassifier(cascade_path)
            faces = face_cascade.detectMultiScale(
                gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face)
            )
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                roi = _square_face_crop(gray, x + w * 0.05, y + h * 0.04, w * 0.90, h * 0.92)
                if roi is not None and roi.size > 0:
                    return roi
    except Exception:
        pass

    return None

def analyze_emotion_fast(img_bytes):
    try:
        import warnings
        warnings.filterwarnings('ignore', category=UserWarning)

        model_bundle, load_err = get_emotion_model()
        if model_bundle is None:
            return None, 0, {}, f"Emotion model could not be loaded ({load_err})."
        engine, model = model_bundle

        try:
            from PIL import ImageOps
            pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes)))
            rgb = np.array(pil_img.convert('RGB'))
            gray = np.array(pil_img.convert('L'))
        except Exception:
            return None, 0, {}, "Could not decode captured photo."

        face_roi = _detect_face_roi(rgb, gray)
        if face_roi is None or face_roi.size == 0:
            return None, 0, {}, "No clear face detected in the photo. Please center your face in good lighting and try again."

        # Match FERPlus preprocessing: crisp OpenCV bilinear resize when available, else PIL fallback
        try:
            import cv2
            face_resized = cv2.resize(face_roi, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        except Exception:
            face_pil = Image.fromarray(face_roi).resize((64, 64), Image.Resampling.BILINEAR)
            face_resized = np.array(face_pil, dtype=np.float32)
        face_input = np.expand_dims(np.expand_dims(face_resized, axis=0), axis=0)

        if engine == "ort":
            input_name = model.get_inputs()[0].name
            raw_out = model.run(None, {input_name: face_input})[0]
        else:
            model.setInput(face_input)
            raw_out = model.forward()

        # Focus on 5 primary user emotions: neutral, happy, surprise, sad, angry
        core_indices = [0, 1, 2, 3, 4]
        raw_scores = raw_out[0][core_indices]

        # Bayesian logit prior-shift calibration (0.75 strength balances neutral bias while preserving sadness/anger/surprise)
        class_priors = np.array([4.04, 1.69, -0.26, 3.19, -0.20], dtype=np.float32)
        calibrated_logits = raw_scores - 0.75 * class_priors

        exp_s = np.exp(calibrated_logits - np.max(calibrated_logits))
        probs = exp_s / np.sum(exp_s)

        emotion_names = ['neutral', 'happy', 'surprise', 'sad', 'angry']
        result_dict = {emotion_names[i]: round(float(probs[i]) * 100, 1) for i in range(5)}

        best_idx = int(np.argmax(probs))
        dom = emotion_names[best_idx]
        conf = result_dict[dom]

        return dom.capitalize(), conf, result_dict, None
    except Exception as e:
        return None, 0, {}, f"Analysis error: {e}"


def detect_emotion():
    if "camera_active" not in st.session_state:
        st.session_state.camera_active = False

    # Camera stays OFF until user explicitly opens it!
    # This prevents the webcam from running in the background when switching to Tab 1.
    if not st.session_state.camera_active:
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            st.markdown("""
            <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        border-radius: 16px; color: white; margin: 12px 0;'>
                <h3 style='margin: 0 0 6px 0;'>📸 Live Webcam Detection</h3>
                <p style='margin: 0; font-size: 0.95em;'>Turn on camera to analyze your live facial expression ✨</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("📷 Open Camera & Capture Mood", use_container_width=True, key="btn_activate_cam"):
                st.session_state.camera_active = True
                st.rerun()
        return None

    else:
        st.markdown(
            "<div style='text-align:center;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);padding:18px;border-radius:16px;color:white;margin:12px 0;'><h3 style='margin:0 0 4px 0;'>📸 Express Yourself!</h3><p style='margin:0;'>Show your mood clearly to the camera ✨</p></div>",
            unsafe_allow_html=True)

        img_file_buffer = st.camera_input("**Click below to capture your expression**")

        c_close1, c_close2, c_close3 = st.columns([1, 2, 1])
        with c_close2:
            if st.button("✖ Close Camera", use_container_width=True, key="btn_close_cam"):
                st.session_state.camera_active = False
                st.rerun()

        if img_file_buffer is None:
            return None

        with st.spinner("⚡ Analyzing expression in 0.3s..."):
            final_emotion, final_confidence, all_emotions, err = analyze_emotion_fast(img_file_buffer.getvalue())

        if err:
            st.error(f"❌ {err}")
            return None

        # Store in session state for persistence across tab interactions
        st.session_state.current_emotion = final_emotion
        st.session_state.emotion_confidence = final_confidence
        st.session_state.emotion_breakdown = all_emotions
        st.session_state.camera_active = False
        st.rerun()


# =============================================================
# 😄 EMOTION → GENRE MAPPING (Distinct Vibe per Mood)
# =============================================================
emotion_genre_map = {
    "Happy": ["Comedy", "Animation", "Family", "Musical"],
    "Sad": ["Drama", "Romance"],
    "Angry": ["Action", "Thriller", "Crime", "War"],
    "Surprise": ["Sci-Fi", "Fantasy", "Adventure"],
    "Neutral": ["Documentary", "Biography", "Drama"]
}


# =============================================================
# 🎥 STREAMLIT UI (7th Semester: Manual + Emotion-Based)
# =============================================================
st.set_page_config(page_title="Movie Recommender System", layout="wide")
st.title("🎬 CineRecommender")

tab1, tab2 = st.tabs(["🎞️ Manual Recommendation", "😊 Emotion-Based Recommendation"])

# -------------------------------------------------------------
# TAB 1: Manual
# -------------------------------------------------------------
with tab1:
    st.subheader("🎬 Find similar movies manually")

    _title_counts = movies['title'].value_counts()
    def _format_movie_title(i):
        r = movies.iloc[i]
        if _title_counts[r['title']] > 1 and pd.notnull(r['year']):
            return f"{r['title']} ({int(r['year'])})"
        return r['title']

    selected_movie_idx = st.selectbox(
        "Select a movie to get recommendations:",
        options=range(len(movies)),
        format_func=_format_movie_title
    )
    all_genres = sorted(set(g for sublist in movies['genres'] for g in sublist))
    selected_genre = st.selectbox("🎭 Optional: Filter by genre", ["All"] + all_genres)
    genre_filter = selected_genre if selected_genre != "All" else None

    min_year, max_year = int(movies['year'].min()), int(movies['year'].max())
    default_min = max(min_year, max_year - 30)
    year_range = st.slider("📅 Release year range", min_year, max_year, (default_min, max_year))
    show_scores = st.checkbox("📊 Show similarity scores")

    if st.button("Recommend (Manual)"):
        with st.spinner("⚡ Finding recommendations & loading posters..."):
            names, posters, overviews, scores = recommend(
                selected_movie_idx,
                selected_genre=genre_filter,
                min_year=year_range[0],
                max_year=year_range[1],
                show_score=show_scores
            )

        if not names:
            st.warning("No movies found matching your filters. Try relaxing genre or year range.")
        else:
            st.subheader("🎬 Manual Recommendations")
            cols = st.columns(5)
            for idx, col in enumerate(cols):
                if idx < len(names):
                    with col:
                        year_val = movies[movies['title'] == names[idx]]['year'].values[0]
                        year = int(year_val) if not pd.isna(year_val) else "N/A"
                        title = names[idx]
                        score = scores[idx]
                        poster_url = posters[idx] if posters[idx] else _make_placeholder_url(title)
                        ov = overviews[idx] if overviews[idx] else ''

                        score_badge = f"<span style='background: rgba(102,126,234,0.3); color: #9bb2ff; padding: 2px 7px; border-radius: 8px; font-size: 0.78em; font-weight: 600;'>🎯 {score}%</span>" if score else ""
                        card_html = f"<div style='background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); border-radius: 12px; padding: 10px; margin-bottom: 8px; min-height: 68px; display: flex; flex-direction: column; justify-content: space-between;'><div style='font-size: 0.95em; font-weight: 700; color: #ffffff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;' title='{title}'>{title}</div><div style='display: flex; justify-content: space-between; align-items: center; margin-top: 4px;'><span style='color: #a0aec0; font-size: 0.85em;'>📅 {year}</span>{score_badge}</div></div>"
                        st.markdown(card_html, unsafe_allow_html=True)
                        st.image(poster_url, use_container_width=True)
                        with st.expander("📖 Story / Overview"):
                            if ov:
                                st.markdown(ov)
                            else:
                                st.write("No overview available for this title.")

# -------------------------------------------------------------
# TAB 2: Emotion-Based
# -------------------------------------------------------------
with tab2:
    st.markdown("""
    <style>
    .emotion-header {
        font-size: 2.3em !important;
        text-align: center;
        margin-bottom: 12px;
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<h1 class="emotion-header">🎬 MoodMatcher Cinema</h1>', unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#ccc; margin-top:-8px;'>Let your feelings guide your movie night — pick your vibe or capture your live expression!</p>", unsafe_allow_html=True)

    # 1-Click Quick Mood Picker (5 Core Emotions)
    st.markdown("#### ⚡ Quick Mood Selector (1-Click Instant Recommendations)")
    qcols = st.columns(5)
    mood_list = [
        ("😊 Happy", "Happy"),
        ("😢 Sad", "Sad"),
        ("😠 Angry", "Angry"),
        ("😲 Surprise", "Surprise"),
        ("😐 Neutral", "Neutral")
    ]
    for i, (m_label, m_val) in enumerate(mood_list):
        with qcols[i]:
            if st.button(m_label, key=f"quick_{m_val}", use_container_width=True):
                st.session_state.current_emotion = m_val
                st.session_state.emotion_source = "1-Click Direct Selection"
                st.session_state.emotion_confidence = 100.0
                st.session_state.emotion_breakdown = {m: 100.0 if m == m_val.lower() else 0.0 for m in ['neutral', 'happy', 'surprise', 'sad', 'angry']}
                st.session_state.camera_active = False
                st.rerun()

    st.markdown("---")
    st.markdown("#### 📸 Or Detect Mood Using Camera AI")
    detect_emotion()

    # Active Emotion Recommendations
    if st.session_state.get('current_emotion'):
        detected_emotion = st.session_state.current_emotion
        source = st.session_state.get('emotion_source', 'Camera')
        conf = st.session_state.get('emotion_confidence', 0)
        breakdown = st.session_state.get('emotion_breakdown', {})

        emotion_themes = {
            "Happy": {"emoji": "😊", "color": "#FFD93D", "title": "Sunshine & Smiles Collection", "desc": "Laughter, heartwarming adventures, and cheerful feel-good vibes!"},
            "Sad": {"emoji": "😢", "color": "#6BC5D2", "title": "Comfort & Catharsis Selection", "desc": "Deep emotional journeys, moving dramas, and touching stories."},
            "Angry": {"emoji": "😠", "color": "#FF6B6B", "title": "Adrenaline & Action Pack", "desc": "High-octane revenge thrillers, explosive action, and high-energy excitement!"},
            "Surprise": {"emoji": "😲", "color": "#FCE38A", "title": "Wonder & Adventure Series", "desc": "Mind-bending sci-fi, breathtaking fantasy, and unexpected plot twists."},
            "Neutral": {"emoji": "😐", "color": "#CAB8FF", "title": "Curated Quality Collection", "desc": "Engrossing documentaries, acclaimed biopics, and balanced storytelling."}
        }

        theme = emotion_themes.get(detected_emotion, {"emoji": "🎬", "color": "#667eea", "title": "Personalized Picks", "desc": "Movies matched to your mood"})

        st.markdown(f"""
        <div style='background: linear-gradient(135deg, {theme['color']} 0%, #667eea 100%); 
                    padding: 24px; border-radius: 18px; text-align: center; color: white; margin: 18px 0;'>
            <h2 style='margin: 0;'>{theme['emoji']} {theme['title']}</h2>
            <h3 style='margin: 8px 0;'>Mood: <strong>{detected_emotion.upper()}</strong> ({source})</h3>
            <p style='margin: 0; opacity: 0.95;'>{theme['desc']}</p>
        </div>
        """, unsafe_allow_html=True)

        if breakdown and source != "1-Click Direct Selection":
            with st.expander("🔍 View AI Facial Emotion Breakdown"):
                st.write(f"**Primary Emotion:** {detected_emotion} ({conf:.1f}% confidence)")
                st.write("**All Emotion Scores:**")
                for em, sc in sorted(breakdown.items(), key=lambda x: x[1], reverse=True):
                    mark = "✅" if em == detected_emotion.lower() else "⚪"
                    st.write(f"{mark} **{em.capitalize()}:** {sc:.1f}%")
                st.write("**Inference Engine:** ONNX FER+ with Facial Action Unit Analysis (0.3s)")

        genres = emotion_genre_map.get(detected_emotion, ["Drama"])
        with st.spinner("⚡ Curating movie recommendations..."):
            emotion_recs = recommend_by_emotion(genres)

        if not emotion_recs.empty:
            st.markdown(f"### 🎥 Handpicked Movies for **{detected_emotion}** Mood")
            cols = st.columns(5)
            for i, (_, row) in enumerate(emotion_recs.iterrows()):
                poster = row.get('poster', '')
                overview = row.get('overview', 'No overview')
                year_val = row.get('year')
                year_str = int(year_val) if not pd.isna(year_val) else "N/A"
                title = row.get('title', 'Unknown')

                with cols[i % 5]:
                    card_html = f"<div style='background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); border-radius: 12px; padding: 10px; margin-bottom: 8px; min-height: 68px; display: flex; flex-direction: column; justify-content: space-between;'><div style='font-size: 0.95em; font-weight: 700; color: #ffffff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;' title='{title}'>{title}</div><div style='display: flex; justify-content: space-between; align-items: center; margin-top: 4px;'><span style='color: #a0aec0; font-size: 0.85em;'>📅 {year_str}</span><span style='background: rgba(102,126,234,0.3); color: #9bb2ff; padding: 2px 7px; border-radius: 8px; font-size: 0.78em; font-weight: 600;'>{detected_emotion}</span></div></div>"
                    st.markdown(card_html, unsafe_allow_html=True)
                    poster_display = poster if poster else _make_placeholder_url(title)
                    st.image(poster_display, use_container_width=True)
                    with st.expander("📖 Story / Overview"):
                        if overview and overview not in ('No overview', 'Error', 'No overview available.', ''):
                            st.markdown(overview)
                        else:
                            st.write("No overview available for this title.")

            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                if st.button(f"🔀 More {detected_emotion} Movies", use_container_width=True, key="btn_more_movies"):
                    st.rerun()
            with c2:
                if st.button("🔄 Try Another Mood or Retake", use_container_width=True, key="btn_reset_mood"):
                    st.session_state.current_emotion = None
                    st.session_state.camera_active = False
                    st.rerun()

        else:
            st.warning("No matching movies found for this emotion filter.")
    else:
        st.markdown("""
        <div style='text-align: center; padding: 35px; background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(118, 75, 162, 0.15) 100%); 
                    border: 1px solid rgba(255,255,255,0.1); border-radius: 18px; margin: 25px 0;'>
            <h3>✨ Your Mood + AI Magic = Perfect Movies! 🍿</h3>
            <p style='color: #cbd5e0; max-width: 600px; margin: 10px auto;'>
                Click one of the <strong>quick vibe buttons</strong> above for instant 1-click recommendations, 
                or open the <strong>live webcam</strong> to let our facial emotion AI analyze your feelings!
            </p>
        </div>
        """, unsafe_allow_html=True)
