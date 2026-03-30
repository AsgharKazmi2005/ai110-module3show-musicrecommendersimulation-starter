# The Mood Machine

The Mood Machine is a simple text classifier that starts with a rule-based approach and can optionally be extended with a small machine learning model. It tries to guess whether a short piece of text sounds **positive**, **negative**, **neutral**, or even **mixed** based on patterns in your data.

This lab gives you hands-on experience with how basic systems work, where they break, and how different modeling choices affect fairness and accuracy. You'll edit code, add data, run experiments, and write a short model card reflection.

---

## Repo Structure

```plaintext
├── dataset.py         # Starter word lists and example posts (you will expand these)
├── mood_analyzer.py   # Rule based classifier with TODOs to improve
├── main.py            # Runs the rule based model and interactive demo
├── ml_experiments.py  # (New) A tiny ML classifier using scikit-learn
├── model_card.md      # Template to fill out after experimenting
└── requirements.txt   # Dependencies for optional ML exploration
```

---

## Getting Started

1. Open this folder in VS Code.
2. Make sure your Python environment is active.
3. Install dependencies:

    ```bash
    pip install -r requirements.txt
    ```

4. Run the rule-based starter:

    ```bash
    python main.py
    ```

If pieces of the analyzer are not implemented yet, you will see helpful errors that guide you to the TODOs.

To try the ML model later, run:

```bash
python ml_experiments.py
```

---

## What You Will Do

During this lab you will:

- Implement the missing parts of the rule based `MoodAnalyzer`.
- Add new positive and negative words.
- Expand the dataset with more posts, including slang, emojis, sarcasm, or mixed emotions.
- Observe unusual or incorrect predictions and think about why they happen.
- Train a tiny machine learning model and compare its behavior to your rule based system.
- Complete the model card with your findings about data, behavior, limitations, and improvements.
- The goal is to help you reason about how models behave, how data shapes them, and why even small design choices matter.

---

## Tips

- Start with preprocessing before updating scoring rules.
- When debugging, print tokens, scores, or intermediate choices.
- Ask an AI assistant to help create edge case posts or unusual wording.
- Try examples that mislead or confuse your model. Failure cases teach you the most.

---

## How The System Works

Real recommender systems, like the ones Spotify or Netflix use, work by finding a way to represent both a user and an item in the same mathematical space, then measuring how close they are. Spotify might represent you as a vector of listening habits, energy preferences, and skip patterns, and represent each song as a vector of audio features. The recommendation is basically: which songs are closest to you? Our version is a simplified simulation of that idea. Instead of learning a vector from your history, we define preferences directly (genre, mood, energy target). Instead of cosine similarity, we compute a weighted score. The system prioritizes **genre first**, then **mood**, then **how close the song's energy is to what you asked for**. That means a song from the right genre will almost always beat a perfect-energy song from the wrong genre. That's intentional, and it reflects how most people describe what they want to hear. They'll say "I want pop" before they say "I want energy 0.75."

**Features used by each `Song` in the catalog:**

| Feature | Type | What it captures |
|---|---|---|
| `title`, `artist` | string | identity / display |
| `genre` | string | categorical match |
| `mood` | string | emotional tone match |
| `energy` | float 0-1 | intensity level |
| `tempo_bpm` | int | pace (display only) |
| `valence` | float 0-1 | positivity/brightness |
| `danceability` | float 0-1 | rhythmic feel (collected, not yet scored) |
| `acousticness` | float 0-1 | organic vs. electronic texture (collected, not yet scored) |

**Features used by each `UserProfile`:**

| Key | What it means |
|---|---|
| `favorite_genre` | The genre the user expects most of their results to come from |
| `favorite_mood` | The emotional tone they want |
| `target_energy` | A 0-1 target. Songs near this value score higher. |
| `target_valence` | A 0-1 target. Songs near this value get a small bonus. |

**Algorithm Recipe (finalized):**

```
score = 0
if song.genre == user.favorite_genre  → +2.0   (strongest signal)
if song.mood  == user.favorite_mood   → +1.0
energy_points = 1.0 - |user.target_energy - song.energy|  → +0 to +1.0
valence_points = 0.5 * (1.0 - |user.target_valence - song.valence|)  → +0 to +0.5
```

Genre is worth twice as much as mood and four times as much as a perfect energy match. That weight felt right after testing it. When I tried making energy the dominant signal instead, songs from totally different genres started flooding the top results in a way that didn't feel right.

**Known bias to watch for:** Because genre is weighted so heavily, this system will rarely surface a song from the "wrong" genre even if it matches well on every other dimension. A classical piano piece and a lo-fi hip-hop beat might feel nearly identical to a particular listener, but this model would never group them together. That's worth keeping in mind.

**Data flow:**

```mermaid
flowchart LR
    A["User Profile\n(genre, mood, energy, valence)"]
    B["Load songs.csv\n→ list of dicts"]
    C["For each song:\nscore_song(user_prefs, song)\n→ (score, reasons)"]
    D["Sort by score\n(highest first)"]
    E["Top-K Results\nwith explanations"]

    A --> C
    B --> C
    C --> D
    D --> E
```

---

## Instructor Summary

The core concept here is that a model is just a set of assumptions we define, and every design choice, from which words you put on a list to how you label an ambiguous post, quietly shapes what the model believes. Students tend to focus on getting accuracy up, but the deeper goal is understanding *why* the model gets things right or wrong. I've taken AI coursework and a lot of the emphasis is on why something was returned. The hardest part for most students is the gap between what they *intend* the model to do and what it actually computes. Edge cases like sarcasm and the relative complexity of human speech are not things we can easily define using rules. AI tools like Copilot are genuinely useful for brainstorming realistic test posts and talking through implementation tradeoffs, but they will also confidently suggest labels for sarcastic or ambiguous examples without flagging the uncertainty, which is exactly the kind of overconfidence students should learn to notice and push back on. If a student is stuck on why their model keeps getting a post wrong, a good nudge is to ask them to trace the prediction by hand and walk through `preprocess`, then `score_text`, then `predict_label` on paper because that almost always reveals whether the issue is a missing word, a tokenization edge case, or a label that was harder to assign than it looked.
