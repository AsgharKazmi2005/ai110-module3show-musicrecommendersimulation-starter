"""
app.py
VibeAI -- Intelligent Music Recommender System
Entry point for all run modes.

Usage:
  python app.py                   Interactive chat (default)
  python app.py --demo            Preset demo inputs showcase
  python app.py --test            Reliability test suite
  python app.py --journey         Guided Mood Journey planner

Requirements:
  pip install -r requirements.txt
  Add your Gemini API key to .env  (GEMINI_API_KEY=...)
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Ensure src/ is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.ai_agent import VibeAIAgent
from src.guardrails import is_valid_recommendation, sanitize_output, validate_input
from src.logger_module import InteractionLogger, setup_logger

# ------------------------------------------------------------------ #
#  Display helpers                                                     #
# ------------------------------------------------------------------ #

BANNER = """
==============================================================
  VibeAI -- Intelligent Music Recommender
  Powered by Gemini AI  |  RAG  |  Mood Journey Planner
==============================================================
"""

HELP_TEXT = """
Commands:
  Just type how you're feeling or what you want to hear.
  dislike <song title>  -- exclude a song from future picks
  summary               -- show session stats
  quit / exit           -- end the session

Example prompts:
  "I'm exhausted after a long week, help me decompress"
  "High-energy gym session playlist"
  "I feel anxious -- help me get to calm"  (triggers Mood Journey)
  "Something for a rainy late-night drive"
"""


def print_result(result: dict) -> None:
    """Pretty-print a recommendation result to stdout."""
    if not result.get("success", True):
        print(f"\n  [!] {result.get('error', 'Unknown error')}\n")
        return

    print(f"\n  {result.get('greeting', '')}\n")

    if result.get("is_journey") and result.get("journey_narrative"):
        print(f"  Mood Journey: {result['journey_narrative']}\n")

    songs = result.get("songs", [])
    if not songs:
        print("  (No songs returned -- try rephrasing your request.)\n")
        return

    for i, song in enumerate(songs, 1):
        phase = f"  [{song.get('phase', '')}]" if song.get("phase") else ""
        print(f"  {i}.{phase} \"{song.get('title', '?')}\" -- {song.get('artist', '?')}")
        print(f"     {song.get('why', '')}")
        print()

    if result.get("closing"):
        print(f"  {result['closing']}")
    if result.get("music_psychology"):
        print(f"\n  Music insight: {result['music_psychology']}")

    quality = result.get("quality_score")
    feature = result.get("feature_used", "N/A")
    if quality:
        print(f"\n  [Quality: {quality}/10 | {feature}]")
    print()


# ------------------------------------------------------------------ #
#  Run modes                                                           #
# ------------------------------------------------------------------ #

def run_interactive(agent: VibeAIAgent, ilogger: InteractionLogger) -> None:
    print(BANNER)
    print(HELP_TEXT)

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            _print_goodbye(ilogger)
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("quit", "exit", "q"):
            _print_goodbye(ilogger)
            break

        if cmd == "summary":
            print(f"\n  {json.dumps(ilogger.get_session_summary(), indent=4)}\n")
            continue

        if cmd.startswith("dislike "):
            title = user_input[8:].strip()
            agent.dislike(title)
            print(f"  Got it -- '{title}' won't appear in future picks.\n")
            continue

        is_valid, reason = validate_input(user_input)
        if not is_valid:
            ilogger.log_guardrail_block(user_input, reason)
            print(f"  [Guardrail] {reason}\n")
            continue

        print("\n  Finding your vibe...\n")
        try:
            result = agent.recommend(user_input)
            print_result(result)
            ilogger.log_interaction(user_input, result)
        except Exception as exc:
            ilogger.log_error(exc, context="interactive_mode")
            print(f"  [Error] {exc}\n")


def run_demo(agent: VibeAIAgent, ilogger: InteractionLogger) -> None:
    print(BANNER)
    demo_inputs = [
        "I'm exhausted after a long week and just want to zone out",
        "I'm about to hit the gym -- I need something intense and motivating",
        "I feel really anxious right now. Help me calm down.",         # Journey
        "Something for a moody late-night highway drive",
        "Sunday morning coffee vibes, nice and chill",
    ]

    for prompt in demo_inputs:
        print(f'\nDemo prompt: "{prompt}"')
        print("-" * 62)

        is_valid, reason = validate_input(prompt)
        if not is_valid:
            print(f"  [Guardrail blocked]: {reason}\n")
            continue

        try:
            result = agent.recommend(prompt)
            print_result(result)
            ilogger.log_interaction(prompt, result)
        except Exception as exc:
            ilogger.log_error(exc, context="demo_mode")
            print(f"  [Error] {exc}\n")

    print("\nSession summary:")
    print(json.dumps(ilogger.get_session_summary(), indent=4))


def run_journey_mode(agent: VibeAIAgent, ilogger: InteractionLogger) -> None:
    """Guided Mood Journey: walk the user through specifying a transition."""
    print(BANNER)
    print("  MOOD JOURNEY PLANNER")
    print("  Tell me your current emotional state and where you want to go.\n")

    try:
        current = input("  I currently feel: ").strip()
        target  = input("  I want to feel:   ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        return

    prompt = f"I feel {current}. Help me transition to feeling {target}."
    is_valid, reason = validate_input(prompt)
    if not is_valid:
        print(f"\n  [Guardrail] {reason}\n")
        return

    print("\n  Designing your mood journey...\n")
    try:
        result = agent.recommend(prompt)
        print_result(result)
        ilogger.log_interaction(prompt, result)
    except Exception as exc:
        ilogger.log_error(exc, context="journey_mode")
        print(f"  [Error] {exc}\n")


# ------------------------------------------------------------------ #
#  Utilities                                                           #
# ------------------------------------------------------------------ #

def _print_goodbye(ilogger: InteractionLogger) -> None:
    print("\n  Goodbye! Here's your session summary:")
    print(f"  {json.dumps(ilogger.get_session_summary(), indent=4)}\n")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="VibeAI -- Gemini-powered intelligent music recommender"
    )
    parser.add_argument("--demo",    action="store_true", help="Run preset demo prompts")
    parser.add_argument("--test",    action="store_true", help="Run reliability test suite")
    parser.add_argument("--journey", action="store_true", help="Guided Mood Journey planner")
    args = parser.parse_args()

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(session_id)
    ilogger = InteractionLogger(logger)

    try:
        agent = VibeAIAgent()
    except EnvironmentError as exc:
        print(f"\n[Setup Error] {exc}\n")
        sys.exit(1)

    if args.test:
        from tests.test_reliability import run_all_tests
        run_all_tests(agent)
    elif args.demo:
        run_demo(agent, ilogger)
    elif args.journey:
        run_journey_mode(agent, ilogger)
    else:
        run_interactive(agent, ilogger)


if __name__ == "__main__":
    main()
