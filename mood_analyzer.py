# mood_analyzer.py
"""
Rule based mood analyzer for short text snippets.

This class starts with very simple logic:
  - Preprocess the text
  - Look for positive and negative words
  - Compute a numeric score
  - Convert that score into a mood label
"""

from typing import List, Dict, Tuple, Optional

from dataset import POSITIVE_WORDS, NEGATIVE_WORDS

# Words that flip the sentiment of the next signal word.
NEGATION_WORDS = {"not", "no", "never", "don't", "cant", "can't", "won't", "didn't", "isn't", "aren't"}

# Emoji → score contribution.  Negative values for sad/sarcasm, positive for joy/love.
EMOJI_SCORES: Dict[str, int] = {
    "😭": -1, "😢": -1, "😞": -1, "😠": -1, "😡": -1,
    "🙃": -1,   # upside-down smile — common sarcasm marker
    "💀": -1,   # "dead" / overwhelmed (often self-deprecating)
    "🎉": 1, "😊": 1, "😄": 1, "😂": 1, "❤️": 1, "✨": 1, "🐶": 1,
}


class MoodAnalyzer:
    """
    A very simple, rule based mood classifier.
    """

    def __init__(
        self,
        positive_words: Optional[List[str]] = None,
        negative_words: Optional[List[str]] = None,
    ) -> None:
        # Use the default lists from dataset.py if none are provided.
        positive_words = positive_words if positive_words is not None else POSITIVE_WORDS
        negative_words = negative_words if negative_words is not None else NEGATIVE_WORDS

        # Store as sets for faster lookup.
        self.positive_words = set(w.lower() for w in positive_words)
        self.negative_words = set(w.lower() for w in negative_words)

    # ---------------------------------------------------------------------
    # Preprocessing
    # ---------------------------------------------------------------------

    def preprocess(self, text: str) -> List[str]:
        """
        Convert raw text into a list of tokens the model can work with.

        TODO: Improve this method.

        Right now, it does the minimum:
          - Strips leading and trailing whitespace
          - Converts everything to lowercase
          - Splits on spaces

        Ideas to improve:
          - Remove punctuation
          - Handle simple emojis separately (":)", ":-(", "🥲", "😂")
          - Normalize repeated characters ("soooo" -> "soo")
        """
        cleaned = text.strip().lower()
        raw_tokens = cleaned.split()

        # Strip leading/trailing ASCII punctuation from each token so that
        # "love!" and "love" both match, while leaving emoji characters intact.
        tokens = []
        for tok in raw_tokens:
            tok = tok.strip(".,!?;:\"'()-")
            if tok:
                tokens.append(tok)

        print(f"[preprocess] '{text}' -> {tokens}")
        return tokens

    # ---------------------------------------------------------------------
    # Scoring logic
    # ---------------------------------------------------------------------

    def score_text(self, text: str) -> int:
        """
        Compute a numeric "mood score" for the given text.

        Positive words increase the score.
        Negative words decrease the score.

        TODO: You must choose AT LEAST ONE modeling improvement to implement.
        For example:
          - Handle simple negation such as "not happy" or "not bad"
          - Count how many times each word appears instead of just presence
          - Give some words higher weights than others (for example "hate" < "annoyed")
          - Treat emojis or slang (":)", "lol", "💀") as strong signals
        """
        tokens = self.preprocess(text)
        score = 0
        negate = False  # flips when we just saw a negation word

        for token in tokens:
            # Check if this token is a negation trigger.
            if token in NEGATION_WORDS:
                negate = True
                continue

            # Determine the raw signal for this token.
            word_score = 0
            if token in self.positive_words:
                word_score = 1
            elif token in self.negative_words:
                word_score = -1
            else:
                # Check whether any known emoji appears inside this token
                # (handles cases like "😭🎉" that arrive as one unsplit chunk).
                for emoji, val in EMOJI_SCORES.items():
                    if emoji in token:
                        word_score += val

            # Apply negation: flip the signal, then reset the flag.
            if word_score != 0:
                if negate:
                    word_score = -word_score
                negate = False  # negation consumed

            score += word_score

        return score

    # ---------------------------------------------------------------------
    # Label prediction
    # ---------------------------------------------------------------------

    def predict_label(self, text: str) -> str:
        """
        Turn the numeric score for a piece of text into a mood label.

        The default mapping is:
          - score > 0  -> "positive"
          - score < 0  -> "negative"
          - score == 0 -> "neutral"

        TODO: You can adjust this mapping if it makes sense for your model.
        For example:
          - Use different thresholds (for example score >= 2 to be "positive")
          - Add a "mixed" label for scores close to zero
        Just remember that whatever labels you return should match the labels
        you use in TRUE_LABELS in dataset.py if you care about accuracy.
        """
        score = self.score_text(text)

        # Count raw positive and negative signals to detect "mixed" posts —
        # posts where both kinds of sentiment appear regardless of the net score.
        tokens = self.preprocess(text)
        pos_hits = 0
        neg_hits = 0
        for token in tokens:
            if token in self.positive_words:
                pos_hits += 1
            elif token in self.negative_words:
                neg_hits += 1
            else:
                for emoji, val in EMOJI_SCORES.items():
                    if emoji in token:
                        if val > 0:
                            pos_hits += 1
                        elif val < 0:
                            neg_hits += 1

        if pos_hits > 0 and neg_hits > 0:
            return "mixed"
        elif score > 0:
            return "positive"
        elif score < 0:
            return "negative"
        else:
            return "neutral"

    # ---------------------------------------------------------------------
    # Explanations (optional but recommended)
    # ---------------------------------------------------------------------

    def explain(self, text: str) -> str:
        """
        Return a short string explaining WHY the model chose its label.

        TODO:
          - Look at the tokens and identify which ones counted as positive
            and which ones counted as negative.
          - Show the final score.
          - Return a short human readable explanation.

        Example explanation (your exact wording can be different):
          'Score = 2 (positive words: ["love", "great"]; negative words: [])'

        The current implementation is a placeholder so the code runs even
        before you implement it.
        """
        tokens = self.preprocess(text)

        positive_hits: List[str] = []
        negative_hits: List[str] = []
        score = 0

        for token in tokens:
            if token in self.positive_words:
                positive_hits.append(token)
                score += 1
            if token in self.negative_words:
                negative_hits.append(token)
                score -= 1

        return (
            f"Score = {score} "
            f"(positive: {positive_hits or '[]'}, "
            f"negative: {negative_hits or '[]'})"
        )
