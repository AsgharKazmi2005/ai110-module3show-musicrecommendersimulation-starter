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
