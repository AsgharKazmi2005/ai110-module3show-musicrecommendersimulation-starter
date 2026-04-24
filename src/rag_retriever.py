"""
rag_retriever.py
Retrieval-Augmented Generation (RAG) component for VibeAI.

songs.csv is the knowledge base. This module:
  1. Loads and indexes the song catalog at startup.
  2. Retrieves the most relevant songs given structured user preferences.
  3. Formats retrieved songs into a compact context block for the LLM.

The retriever is the "R" in RAG — it runs BEFORE the LLM call so the
LLM receives grounded, catalog-specific context rather than hallucinating
song titles or artists.
"""

import os
from typing import Dict, List

from src.recommender import load_songs, recommend_songs


class SongKnowledgeBase:
    """
    In-memory index of the song catalog with structured retrieval.

    Indexes:
      - mood_index: mood → [songs]
      - genre_index: genre → [songs]

    These allow fast metadata lookups and inform the LLM about what
    options actually exist before it generates a response.
    """

    def __init__(self, songs_path: str = None):
        path = songs_path or os.getenv("SONGS_DB_PATH", "data/songs.csv")
        self.songs: List[Dict] = load_songs(path)
        self._mood_index: Dict[str, List[Dict]] = {}
        self._genre_index: Dict[str, List[Dict]] = {}
        self._build_indexes()

    # ------------------------------------------------------------------ #
    #  Index management                                                    #
    # ------------------------------------------------------------------ #

    def _build_indexes(self) -> None:
        for song in self.songs:
            self._mood_index.setdefault(song["mood"], []).append(song)
            self._genre_index.setdefault(song["genre"], []).append(song)

    def all_moods(self) -> List[str]:
        return sorted(self._mood_index.keys())

    def all_genres(self) -> List[str]:
        return sorted(self._genre_index.keys())

    def catalog_summary(self) -> str:
        """Human-readable summary of the catalog for LLM system prompts."""
        return (
            f"Catalog: {len(self.songs)} songs | "
            f"Genres: {', '.join(self.all_genres())} | "
            f"Moods: {', '.join(self.all_moods())}"
        )

    # ------------------------------------------------------------------ #
    #  Retrieval                                                           #
    # ------------------------------------------------------------------ #

    def retrieve(self, user_prefs: Dict, k: int = 5) -> List[Dict]:
        """
        Score every song against user_prefs and return the top-k results.
        Each result is a dict: {"song": ..., "score": ..., "reasons": [...]}
        """
        return recommend_songs(user_prefs, self.songs, k=k)

    def retrieve_for_journey(
        self, phases: List[Dict], k_per_phase: int = 2
    ) -> List[Dict]:
        """
        Retrieve songs for a multi-phase mood journey.

        Each element of `phases` is a user_prefs dict that also carries
        a "phase_label" key. Retrieved songs are tagged with their phase
        so the LLM can order them into a coherent arc.
        """
        journey_results: List[Dict] = []
        seen_titles: set = set()

        for phase in phases:
            candidates = self.retrieve(phase, k=k_per_phase + 2)
            added = 0
            for candidate in candidates:
                title = candidate["song"]["title"]
                if title not in seen_titles and added < k_per_phase:
                    candidate["phase"] = phase.get("phase_label", "")
                    journey_results.append(candidate)
                    seen_titles.add(title)
                    added += 1

        return journey_results

    # ------------------------------------------------------------------ #
    #  Context formatting (RAG output → LLM input)                        #
    # ------------------------------------------------------------------ #

    def format_as_context(self, results: List[Dict]) -> str:
        """
        Serialize retrieved songs into a compact, LLM-readable context block.
        This is injected into the generation prompt so the LLM only
        recommends songs that actually exist in the catalog.
        """
        if not results:
            return "RETRIEVED SONGS: (none found matching your preferences)"

        lines = [f"RETRIEVED SONGS FROM KNOWLEDGE BASE ({len(results)} candidates):"]
        for i, r in enumerate(results, 1):
            s = r["song"]
            phase_tag = f" [{r['phase']}]" if r.get("phase") else ""
            lines.append(
                f"  {i}.{phase_tag} \"{s['title']}\" by {s['artist']} "
                f"| genre={s['genre']}, mood={s['mood']}, "
                f"energy={s['energy']}, valence={s['valence']}, "
                f"tempo={s['tempo_bpm']}bpm "
                f"| match_score={r['score']} ({'; '.join(r['reasons'])})"
            )
        return "\n".join(lines)
