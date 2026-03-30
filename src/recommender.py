"""
recommender.py
Core logic for the VibeFinder song recommender.
"""

import csv
from typing import Dict, List, Tuple


def load_songs(filepath: str = "data/songs.csv") -> List[Dict]:
    """Load songs from a CSV file and convert numeric fields to float/int."""
    songs = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["energy"] = float(row["energy"])
            row["tempo_bpm"] = int(row["tempo_bpm"])
            row["valence"] = float(row["valence"])
            row["danceability"] = float(row["danceability"])
            row["acousticness"] = float(row["acousticness"])
            songs.append(row)
    return songs


def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """
    Score one song against user preferences.

    Scoring recipe:
      +2.0  genre match (strongest signal — genre is how most people
             describe what they want to hear)
      +1.0  mood match
      +0–1.0 energy similarity (1.0 minus the absolute gap)
      +0–0.5 valence similarity (0.5 minus half the absolute gap)

    Returns a (score, reasons) tuple so callers can show the user
    exactly why a song ranked where it did.
    """
    score = 0.0
    reasons: List[str] = []

    # --- Genre (worth the most: defines the fundamental "type" of music) ---
    if song["genre"] == user_prefs.get("favorite_genre", ""):
        score += 2.0
        reasons.append("genre match (+2.0)")

    # --- Mood ---
    if song["mood"] == user_prefs.get("favorite_mood", ""):
        score += 1.0
        reasons.append("mood match (+1.0)")

    # --- Energy similarity (rewards proximity, not just high/low) ---
    target_energy = user_prefs.get("target_energy", 0.5)
    energy_gap = abs(target_energy - song["energy"])
    energy_points = round(1.0 - energy_gap, 2)
    score += energy_points
    reasons.append(f"energy similarity (+{energy_points})")

    # --- Valence similarity (half-weight: secondary vibe signal) ---
    target_valence = user_prefs.get("target_valence", 0.5)
    valence_gap = abs(target_valence - song["valence"])
    valence_points = round(0.5 * (1.0 - valence_gap), 2)
    score += valence_points
    reasons.append(f"valence similarity (+{valence_points})")

    return round(score, 2), reasons


def recommend_songs(
    user_prefs: Dict, songs: List[Dict], k: int = 5
) -> List[Dict]:
    """Score every song in the catalog and return the top-k results, highest score first."""
    scored = []
    for song in songs:
        score, reasons = score_song(user_prefs, song)
        scored.append({"song": song, "score": score, "reasons": reasons})

    return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]
