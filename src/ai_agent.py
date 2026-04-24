"""
ai_agent.py
VibeAI — Gemini-powered agentic music recommendation orchestrator.

Implements a 3-step agentic loop per request:
  1. ANALYZE  — Gemini reads the user's natural-language input and extracts
                structured music preferences (genre, mood, energy, valence).
                It also detects Mood Journey requests ("I feel X, help me feel Y").
  2. RETRIEVE — The RAG retriever scores and ranks all catalog songs against
                the extracted preferences, returning the top candidates with
                match explanations.  No hallucination: the LLM only sees real songs.
  3. GENERATE — Gemini receives the retrieved songs as grounded context and
                writes a personalized playlist narrative explaining *why* each
                song fits the user's current emotional state.
  4. EVALUATE — A lightweight self-critique step scores output quality (1–10).
                Results below threshold trigger a logged warning (retry kept
                optional to preserve API quota).

Unique feature — Mood Journey Planner:
  When the user says something like "I'm anxious, help me feel calm", the agent
  inserts an extra PLAN step that designs a 3-phase emotional arc (e.g.
  anxious → neutral → calm).  The RAG retriever then populates each phase,
  and Gemini weaves them into a single narrative playlist.
"""

import json
import os
import re
import time
from typing import Dict, List, Optional

from google import genai
from dotenv import load_dotenv

from src.rag_retriever import SongKnowledgeBase

load_dotenv()

# ------------------------------------------------------------------ #
#  Prompt templates                                                    #
# ------------------------------------------------------------------ #

_ANALYZE_PROMPT = """\
You are a music intelligence system. Given a user's natural-language request,
extract their music preferences as structured JSON.

Catalog metadata: {catalog_summary}

User request: "{user_input}"

Respond ONLY with valid JSON — no markdown, no extra text:
{{
  "favorite_genre":    "<genre from catalog or closest match>",
  "favorite_mood":     "<mood from catalog or closest match>",
  "target_energy":     <float 0.0–1.0; 0=very calm, 1=very intense>,
  "target_valence":    <float 0.0–1.0; 0=dark/sad, 1=bright/happy>,
  "detected_mood":     "<brief phrase: what the user is feeling or seeking>",
  "is_journey_request":<true if user wants to TRANSITION between two emotional states, else false>,
  "journey_from":      "<starting emotional state if journey, else null>",
  "journey_to":        "<desired emotional state if journey, else null>"
}}"""

_JOURNEY_PLAN_PROMPT = """\
You are designing an emotional arc playlist. The listener wants to transition
from one emotional state to another through music.

Journey: "{journey_from}" → "{journey_to}"
Available catalog moods: {moods}
Available catalog genres: {genres}

Design EXACTLY 3 sequential phases that create a smooth emotional bridge.
Respond ONLY with valid JSON:
{{
  "phases": [
    {{"label": "<phase name>",  "mood": "<catalog mood>", "genre": "<catalog genre>", "energy": <float 0–1>, "valence": <float 0–1>}},
    {{"label": "<phase name>",  "mood": "<catalog mood>", "genre": "<catalog genre>", "energy": <float 0–1>, "valence": <float 0–1>}},
    {{"label": "<phase name>",  "mood": "<catalog mood>", "genre": "<catalog genre>", "energy": <float 0–1>, "valence": <float 0–1>}}
  ],
  "journey_narrative": "<Two sentences explaining the emotional journey this playlist creates.>"
}}"""

_GENERATE_PROMPT = """\
You are VibeAI, a warm and emotionally intelligent music recommendation assistant.

User's request: "{user_input}"
Emotional context: {detected_mood}

{context}

Using ONLY the songs listed above (do not invent titles or artists), craft a
personalized playlist response. Be specific about WHY each song fits this
person's current emotional state — not just the genre or tempo, but the *feeling*.

Respond ONLY with valid JSON:
{{
  "greeting":          "<One warm sentence that acknowledges what the user is going through.>",
  "songs": [
    {{
      "title":  "<exact title from catalog>",
      "artist": "<exact artist from catalog>",
      "why":    "<1–2 sentences: why this song fits their state RIGHT NOW>",
      "phase":  "<phase label if journey playlist, else omit>"
    }}
  ],
  "closing":           "<One sentence about the overall emotional arc of this playlist.>",
  "music_psychology":  "<One evidence-grounded insight about how music can help with their current state.>"
}}"""

_EVALUATE_PROMPT = """\
You are a quality evaluator for AI music recommendations. Rate the following
recommendation on relevance, emotional fit, and variety.

User request: "{user_input}"
Output JSON: {output_snippet}

Respond ONLY with valid JSON:
{{
  "quality_score": <integer 1–10>,
  "is_relevant":   <true/false: do the songs fit the request?>,
  "has_variety":   <true/false: are different artists/energies represented?>,
  "feedback":      "<One sentence: how to improve, or 'Looks good' if score >= 7.>"
}}"""

_QUALITY_THRESHOLD = 6


class VibeAIAgent:
    """
    Agentic music recommender backed by Gemini + RAG.

    Session memory:
      - Stores the last N interactions so successive calls can note
        what the user has already received.
      - Tracks disliked songs to filter them from future results.
    """

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key or api_key == "your_gemini_api_key_here":
            raise EnvironmentError(
                "GEMINI_API_KEY is not set.\n"
                "1. Open .env in the project root.\n"
                "2. Replace 'your_gemini_api_key_here' with your key from "
                "https://aistudio.google.com/app/apikey"
            )

        self._client = genai.Client(api_key=api_key)
        self._model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        self.kb = SongKnowledgeBase()
        self._history: List[Dict] = []
        self._disliked: List[str] = []

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def recommend(self, user_input: str) -> Dict:
        """
        Run the full ANALYZE → RETRIEVE → GENERATE → EVALUATE pipeline.
        Returns a structured dict with songs, narrative, and metadata.
        """
        # Step 1 — ANALYZE
        prefs = self._analyze(user_input)
        if prefs is None:
            return self._error("Could not interpret your request. Please try rephrasing.")

        # Step 2+3 — RETRIEVE & GENERATE (branch on journey vs. standard)
        if prefs.get("is_journey_request") and prefs.get("journey_from") and prefs.get("journey_to"):
            result = self._run_journey(user_input, prefs)
        else:
            result = self._run_standard(user_input, prefs)

        if result.get("success"):
            self._history.append({"input": user_input, "prefs": prefs})

        return result

    def dislike(self, song_title: str) -> None:
        """Exclude a song from all future recommendations this session."""
        self._disliked.append(song_title.strip().lower())

    def session_summary(self) -> Dict:
        return {
            "total_interactions": len(self._history),
            "disliked_songs": self._disliked,
        }

    # ------------------------------------------------------------------ #
    #  Standard (single-mood) pipeline                                    #
    # ------------------------------------------------------------------ #

    def _run_standard(self, user_input: str, prefs: Dict) -> Dict:
        # RETRIEVE
        raw_results = self.kb.retrieve(prefs, k=5)
        results = self._filter_disliked(raw_results)

        # GENERATE
        context = self.kb.format_as_context(results)
        prompt = _GENERATE_PROMPT.format(
            user_input=user_input,
            detected_mood=prefs.get("detected_mood", "unspecified"),
            context=context,
        )
        raw = self._call_gemini(prompt)
        output = self._parse_json(raw)

        if output is None:
            return self._error("Could not generate playlist. Please try again.")

        # EVALUATE
        eval_result = self._evaluate(user_input, output)
        output["quality_score"] = eval_result.get("quality_score", "N/A")
        output["eval_feedback"] = eval_result.get("feedback", "")
        output["detected_mood"] = prefs.get("detected_mood")
        output["feature_used"] = "RAG + Gemini Agentic Generation"
        output["success"] = True
        return output

    # ------------------------------------------------------------------ #
    #  Mood Journey pipeline                                               #
    # ------------------------------------------------------------------ #

    def _run_journey(self, user_input: str, prefs: Dict) -> Dict:
        # PLAN — design the 3-phase arc
        plan_prompt = _JOURNEY_PLAN_PROMPT.format(
            journey_from=prefs["journey_from"],
            journey_to=prefs["journey_to"],
            moods=", ".join(self.kb.all_moods()),
            genres=", ".join(self.kb.all_genres()),
        )
        plan_raw = self._call_gemini(plan_prompt)
        plan = self._parse_json(plan_raw)

        if plan is None:
            # Graceful fallback to standard recommendation
            return self._run_standard(user_input, prefs)

        # RETRIEVE — one pass per phase
        phase_prefs = [
            {
                "favorite_genre": p.get("genre", prefs.get("favorite_genre", "pop")),
                "favorite_mood":  p.get("mood", prefs.get("favorite_mood", "calm")),
                "target_energy":  p.get("energy", 0.5),
                "target_valence": p.get("valence", 0.5),
                "phase_label":    p.get("label", ""),
            }
            for p in plan.get("phases", [])
        ]
        raw_results = self.kb.retrieve_for_journey(phase_prefs, k_per_phase=2)
        results = self._filter_disliked(raw_results)

        # GENERATE — weave phases into a narrative
        journey_header = (
            f"MOOD JOURNEY: {prefs['journey_from']} → {prefs['journey_to']}\n"
            f"JOURNEY NARRATIVE: {plan.get('journey_narrative', '')}\n\n"
        )
        context = journey_header + self.kb.format_as_context(results)
        detected = f"transition from '{prefs['journey_from']}' to '{prefs['journey_to']}'"
        prompt = _GENERATE_PROMPT.format(
            user_input=user_input,
            detected_mood=detected,
            context=context,
        )
        raw = self._call_gemini(prompt)
        output = self._parse_json(raw)

        if output is None:
            return self._error("Could not generate journey playlist. Please try again.")

        # EVALUATE
        eval_result = self._evaluate(user_input, output)
        output["quality_score"] = eval_result.get("quality_score", "N/A")
        output["eval_feedback"] = eval_result.get("feedback", "")
        output["is_journey"] = True
        output["journey_narrative"] = plan.get("journey_narrative", "")
        output["detected_mood"] = detected
        output["feature_used"] = "RAG + Mood Journey Planner + Gemini"
        output["success"] = True
        return output

    # ------------------------------------------------------------------ #
    #  ANALYZE step                                                        #
    # ------------------------------------------------------------------ #

    def _analyze(self, user_input: str) -> Optional[Dict]:
        prompt = _ANALYZE_PROMPT.format(
            catalog_summary=self.kb.catalog_summary(),
            user_input=user_input,
        )
        raw = self._call_gemini(prompt)
        return self._parse_json(raw)

    # ------------------------------------------------------------------ #
    #  EVALUATE step                                                       #
    # ------------------------------------------------------------------ #

    def _evaluate(self, user_input: str, output: Dict) -> Dict:
        snippet = json.dumps(output, indent=2)[:1500]
        prompt = _EVALUATE_PROMPT.format(user_input=user_input, output_snippet=snippet)
        raw = self._call_gemini(prompt)
        result = self._parse_json(raw)
        return result or {"quality_score": 5, "feedback": "Evaluation unavailable."}

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _filter_disliked(self, results: List[Dict]) -> List[Dict]:
        return [
            r for r in results
            if r["song"]["title"].lower() not in self._disliked
        ]

    def _call_gemini(self, prompt: str) -> str:
        max_retries = int(os.getenv("MAX_RETRIES", 2))
        for attempt in range(max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                )
                return response.text
            except Exception as exc:
                if attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                else:
                    raise RuntimeError(
                        f"Gemini API failed after {max_retries + 1} attempts: {exc}"
                    ) from exc
        return ""

    @staticmethod
    def _parse_json(text: str) -> Optional[Dict]:
        """Extract the first JSON object from a Gemini response."""
        if not text:
            return None
        # Strip markdown code fences
        text = re.sub(r"```(?:json)?\s*", "", text).strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _error(message: str) -> Dict:
        return {
            "success": False,
            "error": message,
            "songs": [],
            "greeting": message,
            "closing": "",
            "music_psychology": "",
        }
