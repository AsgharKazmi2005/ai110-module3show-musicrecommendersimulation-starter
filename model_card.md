# Model Card: Mood Machine

This model card covers both versions of the Mood Machine classifier, a rule-based model built by hand in `mood_analyzer.py`, and a small ML model trained with scikit-learn in `ml_experiments.py`. I ran both and compared them.

---

## 1. Model Overview

**Model type:** The models are rule-based and ML (logistic regression). I used the rule-based one as the main system and the ML model as acomparison.

**Intended purpose:** Classify short social-media-style text snippets into one of four mood labels: `positive`, `negative`, `neutral`, or `mixed`. Think tweet length. Not essays.

**How it works (brief):**

The rule-based model works in three steps. First, `preprocess` lowercases the text and strips punctuation from the edges of each word so "love!" and "love" match the same. Then `score_text` loops over every token and adds +1 for positive words, -1 for negative words, and fixed values for known emojis. If it sees a negation word like "not" or "never", it flips the signal on the next word it scores. Finally, `predict_label` checks both the net score and the raw counts of positive/negative hits, if it found signals on both sides, it returns "mixed" instead of just picking whichever side won.

The ML model converts each post into a bag-of-words vector (CountVectorizer counts how many times each word in the vocabulary appears), then trains a logistic regression classifier on those vectors plus the hand-written labels from `TRUE_LABELS`.

---

## 2. Data

**Dataset description:** The dataset lives in `dataset.py` as `SAMPLE_POSTS`. It started with 6 posts. I added 10 more, bringing the total to 16. Every post has a matching label in `TRUE_LABELS`.

**Labeling process:** I labeled the new posts by reading them as if I'd seen them on social media. Most were straightforward. A few were genuinely hard.

**Important characteristics of the dataset:**
- Short texts (roughly 5–15 words each)
- Includes slang: "ngl", "lowkey", "no cap", "rn", "idk", "kinda"
- Includes emojis: 😭, 🎉, 🙃, ✨, 💀, ❤️, 🐶, 🙂
- Includes sarcasm (two examples)
- Includes negation ("not happy", "no cap")
- Includes mixed-emotion posts (3 labeled `mixed`)

**Possible issues with the dataset:** It's tiny, only 16 examples. The label distribution isn't even (6 negative, 4 positive, 3 mixed, 3 neutral). Every example was written or selected with a specific test case in mind, which means it's not a random sample of real language. It also skews toward younger, English-speaking internet dialect and would probably struggle with older terminologie.

---

## 3. How the Rule-Based Model Works

**Scoring rules:**

- Positive words (from `POSITIVE_WORDS`) → score +1 each
- Negative words (from `NEGATIVE_WORDS`) → score -1 each
- Emojis with fixed scores: 😭→-1, 🙃→-1, 💀→-1, 🎉→+1, ✨→+1, ❤️→+1, 😂→+1, 🐶→+1
- Negation words ("not", "no", "never", "don't", etc.) flip the signal of the next scored word. So "not happy" scores -1 instead of +1.
- Label thresholds: if both positive and negative signals were found (regardless of net score), return "mixed". Otherwise: score > 0 → positive, score < 0 → negative, score = 0 → neutral.

**Strengths:** It's fully transparent as you can trace exactly why any prediction happened. It handles negation decently, which is something simpler models miss entirely. Adding new words or emojis to the scoring table is easy.

**Weaknesses:** It knows nothing about context. It matches individual words, not meaning. Sarcasm completely breaks it.

---

## 4. How the ML Model Works

**Features used:** Bag of words via scikit-learn's `CountVectorizer`. Each post becomes a vector where each dimension is the count of a word from the training vocabulary.

**Training data:** Trained on `SAMPLE_POSTS` and `TRUE_LABELS` from `dataset.py`, 16 examples.

**Training behavior:** The ML model scored 100% on the dataset. That sounds great but it's misleading, it's being tested on the exact same data it trained on. A model that has memorized its training set will always score perfectly on that set. This is called overfitting. There's no separate test set here, so 100% doesn't actually tell us how it would handle a new post.

**Strengths and weaknesses:** The ML model doesn't need explicit word lists or hand-coded rules, it learns patterns from the labeled examples automatically. That's genuinely useful. The problem is it only knows the 16 words and patterns it saw during training. It will confidently misclassify anything that uses different phrasing. It also absorbed whatever label decisions I made, including the borderline ones. If I labeled "ngl this day hit different" wrong, the model just learned that wrong.

---

## 5. Evaluation

**How I evaluated:** Both models were run on the full 16-post `SAMPLE_POSTS` dataset. For the rule-based model, this is a fair evaluation because it doesn't learn from the data. For the ML model, this is training accuracy only, not a real evaluation.

**Rule-based accuracy: 75% (12/16 correct)**
**ML model training accuracy: 100%**


---

## 6. Limitations

**Small dataset.** 16 posts is not enough to generalize. Real mood classifiers train on thousands or millions of examples.

**Sarcasm is basically invisible.** The rule-based model has no way to detect it. "Love that for me 🙃" scores as mixed (love = positive, 🙃 = negative) but it's actually negative. And "I'm fine. totally fine." scores as neutral because there are no signal words. Sarcasm requires understanding tone and context, which neither model does.

**Missing vocabulary.** "Hopeful" isn't in `POSITIVE_WORDS`, so "Feeling tired but kind of hopeful" gets misclassified. The word lists are short and were written quickly. Any word not on the list is invisible to the model.

**The ML model is overtrained.** It has memorized 16 examples. If you give it a sentence with a word it hasn't seen, it will guess based on whatever pattern came closest during training, which could be totally wrong.

---

## 7. Ethical Considerations

**Misclassifying distress.** A message like "I'm fine. totally fine. everything is fine" reads as clear distress to a human but scores `neutral` here. If this model were used in a mental health or safety context, that miss could matter a lot. A system that labels someone as "neutral" when they're struggling is worse than no system at all.

**Cultural and linguistic bias.** The dataset was written in a specific online dialect, Gen Z English, with slang like "ngl", "lowkey", "no cap", and emoji usage patterns from English-speaking internet communities. The rule-based word lists use plain American English. The model will likely perform worse on text that uses different dialects (AAVE, British slang, code-switching), non-English phrases, or more formal language. It's optimized for the way one particular demographic writes casually online.

**Tiny sample, big influence on the ML model.** The ML model's behavior is entirely determined by 16 label decisions made by one person.

**Privacy.** Analyzing someone's mood from their text without their knowledge is an inherently sensitive thing to do, regardless of accuracy. Even a "harmless" mood classifier reflects assumptions about what emotions look like in text.

---

## 8. Ideas for Improvement

- **Add "hopeful", "proud", "grateful", "okay" to the word lists** — obvious gaps that caused real misses.
- **Expand the emoji scoring table** — especially the 🙂 emoji, which commonly signals sarcasm online.
- **Add a real test set** — even 10 posts that are held out and never trained on would give a much more honest accuracy number for the ML model.
- **Try TF-IDF instead of CountVectorizer** — it down-weights common words and might generalize slightly better on short posts.
- **Sarcasm markers** — patterns like repeated "fine", trailing ellipses before something cheerful, or the 🙃 emoji could be treated as automatic negative signals regardless of the surrounding words.
- **More labeled data, more voices** — ideally from people with different writing styles and dialects, not just one person writing test cases.

---
---

# Model Card: VibeFinder 1.0 (Song Recommender)

This section covers the content-based song recommender built in `src/recommender.py`.

---

## 1. Model Name and Goal

**Model name:** VibeFinder 1.0

**Goal:** Given a user profile with a preferred genre, mood, energy level, and valence target, find and rank the songs in the catalog that most closely match those preferences. This is a simulation of content-based filtering — no play history, no collaborative signals, just math on features.

---

## 2. Data Used

**Dataset:** `data/songs.csv` — 20 songs total. I started with 10 hand-selected songs spanning pop, rock, metal, and hip-hop, then added 10 more to cover indie, r&b, classical, and funk. Each song has 8 features: title, artist, genre, mood, energy (0–1), tempo_bpm, valence (0–1), danceability (0–1), and acousticness (0–1).

**Limits of the data:**
- 20 songs is tiny. A real recommender works with millions.
- The genre distribution is uneven: 7 of 20 songs are pop, which means pop listeners get the most variety and everyone else gets limited results.
- Moods are informal labels I assigned. "Intense," "energetic," and "dark" overlap a lot in practice. Two people could reasonably disagree on whether "Good 4 U" is angry or energetic.
- The dataset skews toward mainstream Western music from the 2010s–2020s. It would not serve a user whose taste runs to Afrobeats, K-pop, or jazz.

---

## 3. Algorithm Summary

The recommender scores each song by adding up four components:

- **+2.0** if the song's genre matches the user's favorite genre — this is the largest weight because genre is how most people naturally filter music ("I want hip-hop").
- **+1.0** if the song's mood matches the user's target mood.
- **+0 to +1.0** for energy similarity — calculated as `1.0 - |user_energy - song_energy|`. A perfect match gets 1.0, a completely opposite song gets 0.0.
- **+0 to +0.5** for valence similarity — same idea but half weight, because valence is a softer signal than energy.

The maximum possible score is 4.5. Songs are sorted highest to lowest and the top-k are returned with a plain-language explanation of why they scored that way.

---

## 4. Observed Behavior and Biases

**What worked as expected:** The "Happy Pop Fan" profile correctly surfaced Levitating and Shake It Off at the top (both are pop, happy mood, and near the 0.75 energy target). The "Gym Hero" profile correctly pulled Lose Yourself and HUMBLE. — both are hip-hop, labeled intense, and sit at 0.9 energy.

**The genre filter bubble:** Because genre is weighted at +2.0 and the maximum from all other signals combined is 2.5, a song from the right genre almost always beats a song from the wrong genre — even if the wrong-genre song is a near-perfect match on every other dimension. The "Gym Hero" profile's #3 result was Enter Sandman (Metallica/metal) with only a 1.38 score, while the two hip-hop songs sat at 4.42. A high-energy metal song and a high-energy hip-hop song might genuinely feel similar to some listeners, but this model would never treat them as close.

**Mood underperforms when genres don't overlap:** The "Chill Lofi Listener" profile wanted `mood=calm`, but no indie songs in the dataset are labeled `calm` (the calm song is Clair de Lune, which is classical). So the mood bonus never fired for the best genre matches. The profile still got reasonable results because energy similarity picked up the slack — but it's a sign that the dataset doesn't have enough coverage.

**Danceability and acousticness do nothing:** They're loaded but not scored. A highly acoustic user profile would currently be indistinguishable from one that doesn't care about acousticness.

---

## 5. Evaluation

I tested three distinct user profiles and manually compared the results to intuition:

**"Happy Pop Fan"** (genre=pop, mood=happy, energy=0.75): Results felt right. Levitating and Shake It Off at the top, Blinding Lights and Good 4 U further down. The only surprise was that Bad Guy (dark mood, lower valence) still scored 3.23 because its genre matched — a listener who actually wants happy vibes probably does not want Bad Guy.

**"Chill Lofi Listener"** (genre=indie, mood=calm, energy=0.2): Breathe Me came up first because it's indie and low-energy, but it's actually a deeply sad song — not calm at all. The model can't tell the difference between "calm" and "sad" if neither appears as a mood match. Clair de Lune (the only truly calm song) showed up at #4 despite being the best subjective fit, because it's labeled classical.

**"Gym Hero"** (genre=hip-hop, mood=intense, energy=0.95): This one was the most accurate. Lose Yourself and HUMBLE. are genuinely what someone making that profile wants to hear. The drop-off after #2 was steep (1.38 vs 4.42), which shows the dataset has very few hip-hop options — a real filter bubble caused by data imbalance.

**Weight experiment:** I temporarily doubled energy's weight (from 1.0 max to 2.0 max) and halved genre. The results got noisier — high-energy classical and pop songs started mixing together in ways that didn't feel right. Genre stayed the dominant weight after that.

---

## 6. Limitations and Bias

**The genre weight creates a ceiling for diversity.** A user who says "indie" will only ever see indie songs in their top results, even if a r&b or classical song would be a better match on energy and mood. This is a conscious design choice that happens to also be a bias — it assumes genre is the most important dimension, which isn't true for every listener.

**The dataset has too much pop.** 7 of 20 songs are pop. Pop listeners get reasonable variety; metal listeners have two options, classical has one, funk has one, r&b has one. Any user profile outside of pop or indie is going to hit the bottom of a very shallow barrel very quickly.

**Mood labels are subjective and sparse.** I assigned them, and someone else might have labeled "As It Was" as sad rather than melancholic, or "Good 4 U" as energetic rather than angry. Small labeling differences change scores and rankings.

**No personalization over time.** This system has no memory. It gives the same result every time for the same profile. A real system would update based on skips, likes, and listening patterns.

---

## 7. Intended and Non-Intended Use

**Intended use:** A learning exercise for understanding content-based filtering. Fine for exploring how weighting decisions and dataset composition affect what gets recommended. Good for demos and classroom discussion.

**Not intended for:** Real music discovery. The dataset is too small and the feature coverage is too narrow. It should not be used to make decisions about music licensing, playlist generation for a real product, or any context where a user would expect genuinely personalized results.

---

## 8. Ideas for Improvement

- **Score danceability and acousticness** — they're already in the CSV, they just need weights.
- **Add 50+ songs** with better genre balance — at minimum 5 songs per genre to avoid the pop filter bubble.
- **Normalize the genre weight dynamically** — if a user's favorite genre has fewer than 3 songs in the catalog, reduce the genre bonus so energy and mood can compensate.
- **Separate "mood" into two dimensions** — valence already captures positivity; mood could capture arousal (calm vs. energetic) which would overlap less with energy and give the scoring more resolution.
- **Add a real test set** — define 5 user profiles in advance, manually rank the ideal top-5 for each, and compare to the system's output. Right now there's no way to measure accuracy beyond gut feel.

---

## 9. Personal Reflection

The biggest learning moment was realizing how much the weight numbers actually matter, not in an abstract way but in a tangible "this person's top result just changed" way. I set genre at +2.0 kind of instinctively — it felt like genre was the most important thing — but when I ran the profiles, I could immediately see that it was almost too strong. Songs from the right genre were always winning, even when they were a poor fit on every other dimension. That's not wrong, it's a design choice, but it made the system feel less like a recommender and more like a genre filter with extra steps.

AI tools were genuinely helpful for thinking through the scoring formula. When I asked about how to reward proximity rather than just high-or-low values for a numeric feature, the explanation of `1.0 - |gap|` was clear and immediately useful. Where I had to be more careful was with dataset suggestions — the AI would confidently generate song features that felt realistic but weren't necessarily internally consistent (a "calm" song with energy 0.8, for instance). I ended up checking every row manually before trusting it.

The thing that surprised me most is how much a recommendation can feel right even when the algorithm is extremely simple. Levitating showing up first for a "happy pop fan" feels satisfying even though all that happened was some addition. That gap between "this is just arithmetic" and "this feels like it understands me" is exactly what makes recommender systems interesting — and also exactly why they need to be documented carefully, because the math can be hiding assumptions the user never agreed to.
