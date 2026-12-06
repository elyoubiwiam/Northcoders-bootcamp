# Ye Olde Chatbot

A command line chatbot that runs a small language model on your own machine and answers in olde English. I built it for the Northcoders AI & ML bootcamp.

## Features

- Chats in the terminal using TinyLlama (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`) from Hugging Face
- Remembers the whole conversation, so replies can refer back to earlier messages
- Uses a system prompt and a hidden example conversation to keep the bot in character
- Uses a GPU when one is available (NVIDIA CUDA or Apple MPS), otherwise the CPU
- Simple `reset` command to start a new conversation

## Setup

You need Python 3.10 or newer.

```bash
git clone <your-repo-url>
cd ye-olde-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the model, which is a couple of GB, so it takes a few minutes.

## Usage

```bash
python main.py
```

Type a message and press Enter. Commands:

- `reset` starts a new conversation
- `quit`, `exit` or `bye` leaves the chat

## How it works

1. The system prompt and a short example conversation are placed at the start of the chat history.
2. Each user message is added to the history in TinyLlama's chat format, with a short hidden reminder to answer in olde English.
3. The whole history is encoded into tokens and passed to the model, which generates a reply.
4. The reply is decoded back into text, cleaned up and added to the history for the next turn.

To change the bot's personality, edit `system_prompt` and `example_conversation` in `chatbot.py`. To try another model, pass its name to `Chatbot(...)` in `main.py`.

## Tests

```bash
pytest
```

The tests do not load the model, so they run quickly.

## Project structure

- `chatbot.py`: the `Chatbot` class (model loading, encoding, decoding, generating replies, history)
- `main.py`: the terminal chat