"""Command-line interface for the emotion classifier."""

import argparse
import logging

from classifier import DEFAULT_MODEL_PATH, EmotionClassifier

EXIT_COMMANDS = {"exit", "quit"}


def respond(classifier, text):
    """Turn what the user typed into the message to show them."""
    if not text.strip():
        return "Please type a sentence."

    prediction = classifier.classify_emotion(text)
    if prediction is None:
        return "I don't recognise any of those words. Try another sentence."
    return f"[Result] {prediction.emotion} ({prediction.confidence:.0%} confident)"


def run(classifier):
    """Keep asking for sentences until the user exits."""
    print("Type a sentence in English and I'll guess the emotion.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            text = input("Enter a sentence to classify: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip().lower() in EXIT_COMMANDS:
            break
        print(respond(classifier, text))

    print("Goodbye!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--debug", action="store_true", help="show debug logs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    try:
        classifier = EmotionClassifier(args.model)
    except FileNotFoundError:
        raise SystemExit(f"No model at {args.model}. Run train_model.py first.")

    run(classifier)


if __name__ == "__main__":
    main()