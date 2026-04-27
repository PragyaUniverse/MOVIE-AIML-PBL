from __future__ import annotations

import os
import pickle
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS


ROOT = Path(__file__).resolve().parent
TOP_K = 5


@dataclass
class RecommendationEngine:
    movies: List[Dict]
    titles: List[str]
    title_to_index: Dict[str, int]
    similarity: np.ndarray
    mode: str

    def recommend(self, title: str, top_k: int = TOP_K) -> Tuple[str, List[Dict]]:
        normalized = title.strip().lower()
        if not normalized:
            raise ValueError("Movie title cannot be empty.")

        best_title = None
        for t in self.titles:
            if t.lower() == normalized:
                best_title = t
                break

        if best_title is None:
            for t in self.titles:
                if normalized in t.lower():
                    best_title = t
                    break

        if best_title is None:
            raise KeyError("Movie not found in model index.")

        idx = self.title_to_index[best_title]
        scores = list(enumerate(self.similarity[idx].tolist()))
        scores.sort(key=lambda x: x[1], reverse=True)

        recs: List[Dict] = []
        rank = 1
        for rec_idx, raw_score in scores:
            if rec_idx == idx:
                continue

            rec_movie = self.movies[rec_idx]
            score_pct = round(float(raw_score) * 100, 2)

            recs.append(
                {
                    "rank": rank,
                    "title": rec_movie["title"],
                    "movie_id": rec_movie.get("movie_id"),
                    "score": score_pct,
                    "score_raw": round(float(raw_score), 5),
                    "model": self.mode,
                    "reason": "Cosine similarity on content features",
                }
            )
            rank += 1
            if len(recs) >= top_k:
                break

        return best_title, recs


def _fallback_engine() -> RecommendationEngine:
    demo = {
        "Avatar": [
            ("Guardians of the Galaxy", 0.82),
            ("Aliens", 0.79),
            ("Star Trek Into Darkness", 0.76),
            ("Battlefield Earth", 0.73),
            ("Alien", 0.71),
        ],
        "Inception": [
            ("Interstellar", 0.91),
            ("The Prestige", 0.87),
            ("Memento", 0.84),
            ("Shutter Island", 0.81),
            ("The Matrix", 0.78),
        ],
        "Gandhi": [
            ("Gandhi, My Father", 0.88),
            ("The Wind That Shakes the Barley", 0.83),
            ("A Passage to India", 0.80),
            ("Guiana 1838", 0.76),
            ("Ramanujan", 0.71),
        ],
    }

    all_titles = sorted({k for k in demo} | {v[0] for vals in demo.values() for v in vals})
    title_to_index = {t: i for i, t in enumerate(all_titles)}
    n = len(all_titles)
    sim = np.eye(n, dtype=float)

    for src, recs in demo.items():
        src_i = title_to_index[src]
        for dst, s in recs:
            dst_i = title_to_index[dst]
            sim[src_i, dst_i] = s
            sim[dst_i, src_i] = max(sim[dst_i, src_i], s * 0.95)

    movies = [{"movie_id": None, "title": t} for t in all_titles]
    return RecommendationEngine(
        movies=movies,
        titles=all_titles,
        title_to_index=title_to_index,
        similarity=sim,
        mode="fallback-demo",
    )


def _pickle_engine() -> RecommendationEngine | None:
    movie_list_path = ROOT / "movie_list.pkl"
    similarity_path = ROOT / "similarity.pkl"
    if not movie_list_path.exists() or not similarity_path.exists():
        return None

    with movie_list_path.open("rb") as f:
        movies_df = pickle.load(f)
    with similarity_path.open("rb") as f:
        similarity = pickle.load(f)

    records = movies_df[["movie_id", "title"]].to_dict("records")
    titles = [row["title"] for row in records]
    title_to_index = {t: i for i, t in enumerate(titles)}
    sim_np = np.array(similarity)

    return RecommendationEngine(
        movies=records,
        titles=titles,
        title_to_index=title_to_index,
        similarity=sim_np,
        mode="trained-pickle-model",
    )


def create_app() -> Flask:
    app = Flask(__name__, static_folder=".", static_url_path="")
    CORS(app)

    engine = _pickle_engine() or _fallback_engine()
    tmdb_api_key = os.environ.get("TMDB_API_KEY", "")

    @app.get("/")
    def index():
        return send_from_directory(ROOT, "movie_recommender_with_posters.html")

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_mode": engine.mode,
                "movie_count": len(engine.titles),
                "tmdb_key_configured": bool(tmdb_api_key),
            }
        )

    @app.get("/api/movies")
    def movies():
        query = request.args.get("q", "").strip().lower()
        limit = min(max(int(request.args.get("limit", 8)), 1), 25)

        if not query:
            picked = engine.titles[:limit]
        else:
            picked = [t for t in engine.titles if query in t.lower()][:limit]

        return jsonify({"movies": picked})

    @app.post("/api/recommend")
    def recommend():
        payload = request.get_json(silent=True) or {}
        title = str(payload.get("title", "")).strip()
        top_k = min(max(int(payload.get("top_k", TOP_K)), 1), 20)

        if not title:
            return jsonify({"error": "title is required"}), 400

        try:
            picked_title, recs = engine.recommend(title, top_k=top_k)
        except KeyError:
            return jsonify({"error": "Movie not found in model index"}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        prediction_summary = {
            "input_title": title,
            "matched_title": picked_title,
            "algorithm": "CountVectorizer + Cosine Similarity",
            "model_mode": engine.mode,
            "top_k": top_k,
            "mean_score": round(float(np.mean([r["score_raw"] for r in recs])), 4) if recs else 0,
            "max_score": max([r["score_raw"] for r in recs], default=0),
        }

        return jsonify(
            {
                "predictions": recs,
                "summary": prediction_summary,
                "tmdb_api_key": tmdb_api_key,
            }
        )

    return app


if __name__ == "__main__":
    def _pick_port(default_port: int = 5000) -> int:
        # Auto-fallback to the next free port to avoid "Address already in use".
        for port in range(default_port, default_port + 30):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sock.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        return default_port

    app = create_app()
    selected_port = _pick_port(5000)
    print(f"Starting Movie Recommender on http://127.0.0.1:{selected_port}")
    app.run(host="0.0.0.0", port=selected_port, debug=True, use_reloader=False)
