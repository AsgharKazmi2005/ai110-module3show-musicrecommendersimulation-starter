# The Mood Machine

The Mood Machine is a simple text classifier that begins with a rule based approach and can optionally be extended with a small machine learning model. It tries to guess whether a short piece of text sounds **positive**, **negative**, **neutral**, or even **mixed** based on patterns in your data.

This lab gives you hands on experience with how basic systems work, where they break, and how different modeling choices affect fairness and accuracy. You will edit code, add data, run experiments, and write a short model card reflection.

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

## Instructor Summary

The core concept here is that a model is just a set of assumptions we define, and every design choice, from which words you put on a list to how you label an ambiguous post, quietly shapes what the model believes. Students tend to focus on getting accuracy up, but the deeper goal is understanding *why* the model gets things right or wrong. I've taken AI coursework and a lot of the emphasis is one why something was returned. The hardest part for most students is the gap between what they *intend* the model to do and what it actually computes. For example, edge cases like sarcasm and the relative complexity of human speech is not something we can easily define using rules. AI tools like Copilot are genuinely useful for brainstorming realistic test posts and talking through implementation tradeoffs, but they will also confidently suggest labels for sarcastic or ambiguous examples without flagging the uncertainty, which is exactly the kind of overconfidence students should learn to notice and push back on. If a student is stuck on why their model keeps getting a post wrong, a good nudge is to ask them to trace the prediction by hand and walk through `preprocess`, then `score_text`, then `predict_label` on paper because that almost always reveals whether the issue is a missing word, a tokenization edge case, or a label that was harder to assign than it looked.
