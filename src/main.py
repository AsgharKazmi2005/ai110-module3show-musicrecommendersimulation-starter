"""
main.py
CLI entry point for the VibeFinder song recommender.
Run with:  python -m src.main
"""

from src.recommender import load_songs, recommend_songs


def print_recommendations(
    profile_name: str, user_prefs: dict, songs: list, k: int = 5
) -> None:
    """Print a clean, readable recommendation list for one user profile."""
    print(f"\n{'=' * 58}")
    print(f"  Profile: {profile_name}")
    print(f"  Prefs  : genre={user_prefs.get('favorite_genre')} | "
          f"mood={user_prefs.get('favorite_mood')} | "
          f"energy={user_prefs.get('target_energy')}")
    print(f"{'=' * 58}")

    results = recommend_songs(user_prefs, songs, k)
    for i, result in enumerate(results, 1):
        song = result["song"]
        score = result["score"]
        reasons = result["reasons"]
        print(f"\n  #{i}  {song['title']}  —  {song['artist']}")
        print(f"       Genre: {song['genre']}  |  Mood: {song['mood']}  |  "
              f"Energy: {song['energy']}  |  BPM: {song['tempo_bpm']}")
        print(f"       Score: {score}")
        print(f"       Why:   {',  '.join(reasons)}")


def main() -> None:
    songs = load_songs("data/songs.csv")
    print(f"Loaded songs: {len(songs)}")

    # --- Three distinct user profiles for evaluation ---

    profiles = {
        "Happy Pop Fan": {
            "favorite_genre": "pop",
            "favorite_mood": "happy",
            "target_energy": 0.75,
            "target_valence": 0.85,
        },
        "Chill Lofi Listener": {
            "favorite_genre": "indie",
            "favorite_mood": "calm",
            "target_energy": 0.2,
            "target_valence": 0.5,
        },
        "Gym Hero": {
            "favorite_genre": "hip-hop",
            "favorite_mood": "intense",
            "target_energy": 0.95,
            "target_valence": 0.35,
        },
    }

    for name, prefs in profiles.items():
        print_recommendations(name, prefs, songs)

    print(f"\n{'=' * 58}")
    print("  Done. Try editing the profiles in src/main.py")
    print(f"{'=' * 58}\n")


if __name__ == "__main__":
    main()
