"""Chat with the emotion classifier in natural language."""

import argparse
import logging

from batch import classify_messages, read_messages
from chatbot import STYLES, EmotionChatbot
from classifier import DEFAULT_MODEL_PATH, EmotionClassifier
from history import setup_history
from language_model import LanguageModel
from retriever import Retriever, load_chunks

EXIT_COMMANDS = {"exit", "quit"}


def run(chatbot):
    """Chat until the user exits."""
    print("Assistant: Hi! Tell me something and I'll guess the feeling in it.")
    print("Assistant: Type 'exit' or 'quit' when you're done.")
    print("(This chat is saved to logs/history.log on your computer.)\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in EXIT_COMMANDS:
            break
        if message:
            print(f"Assistant: {chatbot.reply(message)}")

    print("Assistant: Goodbye!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--debug", action="store_true", help="show debug logs")
    parser.add_argument("--style", choices=STYLES, default="friendly")
    parser.add_argument("--file", help="classify a .txt or .csv file")
    parser.add_argument(
        "--knowledge", default="knowledge", help="a .txt file or folder"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    if args.debug:
        for name in ("chatbot", "classifier", "language_model", "retriever"):
            logging.getLogger(name).setLevel(logging.DEBUG)

    try:
        classifier = EmotionClassifier(args.model)
    except FileNotFoundError:
        raise SystemExit(f"No model at {args.model}. Run train_model.py first.")

    if args.file:
        try:
            messages = read_messages(args.file)
        except ValueError as error:
            raise SystemExit(str(error))
        print("\n".join(classify_messages(classifier, messages)))
        return

    try:
        chunks = load_chunks(args.knowledge)
    except (ValueError, OSError) as error:
        raise SystemExit(f"I couldn't read the knowledge files: {error}")

    print("Loading the models...")
    try:
        retriever = Retriever(chunks)
        language_model = LanguageModel()
    except (ImportError, OSError) as error:
        raise SystemExit(f"I couldn't load a model: {error}")

    setup_history()
    run(EmotionChatbot(classifier, language_model, args.style, retriever))


if __name__ == "__main__":
    main()