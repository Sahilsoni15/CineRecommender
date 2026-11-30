# 🎬 CineRecommender: Intelligent Movie Recommender System

An AI-powered Movie Recommender web application built with **Streamlit**, combining **Content-Based Filtering (Cosine Similarity)** and **Deep Learning Facial Emotion Recognition (ONNX FERPlus)**.

---

## 🌟 Key Features

### 1. 🎞️ Manual Movie Recommendation
- **Content-Based Filtering**: Recommends similar movies using precomputed cosine similarity over vectorized metadata (`similarity_top1500.pkl`, top-1500 nearest neighbors per movie across 15,569 unique titles).
- **Genre & Year Filters**: Filter recommendations by genre and release year range.
- **Pre-Cached TMDB Posters & Overviews**: Instant loading from `poster_cache.json` (15,569 movies pre-cached) with optional live TMDB API fallback via environment variables / Streamlit secrets (`TMDB_API_KEY`).
- **Similarity Score Display**: Shows percentage match scores for recommended titles.

### 2. 😊 Emotion-Based Recommendation
- **Real-Time Webcam Mood Detection**: Captures facial expressions directly in the browser.
- **Lightweight ONNX Model**: Uses an optimized FERPlus CNN model (`emotion_model.onnx`) running inference cleanly in `< 0.3s` without TensorFlow overhead.
- **5 Core Human Emotions**: `Happy`, `Sad`, `Angry`, `Surprise`, `Neutral` (with 1-click quick mood buttons + camera AI detection).
- **Interactive Shuffle**: Browse recommendations with full plot overviews and instant `🔀 More Movies` shuffle.

---

## 🚀 Local Installation & Running

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sahilsoni15/CineRecommender.git
   cd CineRecommender
   ```

2. **Create & activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Configure TMDB API key for live fallback:**
   All 15,569 movies are already pre-cached in `poster_cache.json`. If you also want live TMDB fallback, set `TMDB_API_KEY` in `.streamlit/secrets.toml` (gitignored) or as an environment variable:
   ```bash
   export TMDB_API_KEY="your_tmdb_api_key"
   ```

5. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Streamlit Community Cloud Deployment

Optimized for **Streamlit Community Cloud** (`share.streamlit.io`):
- All repository files strictly under GitHub's 100 MB limit (`similarity_top1500.pkl`: ~89 MB, `emotion_model.onnx`: ~33 MB, `poster_cache.json`: ~5.3 MB).
- `packages.txt` included for Linux system libraries (`cmake`, `build-essential`, `libgl1`, `libglib2.0-0`).
- `requirements.txt` uses `opencv-python-headless` to prevent GUI library issues in cloud containers.
