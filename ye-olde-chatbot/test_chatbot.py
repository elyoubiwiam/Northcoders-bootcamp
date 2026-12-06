from chatbot import Chatbot, greet


def make_bot_without_model():
    # Skip __init__ so the tests do not download or load the model
    bot = Chatbot.__new__(Chatbot)
    bot.system_prompt = "<|system|>\nTest prompt.<|end|>\n"
    bot.example_conversation = ""
    bot.chat_history = bot.system_prompt
    return bot


def test_greet_returns_greeting():
    assert greet("Wiam") == "Hello, Wiam! Welcome to Ye Olde Chatbot."


def test_reset_history_restores_starting_prompt():
    bot = make_bot_without_model()
    bot.chat_history += "<|user|>\nHello<|end|>\n"

    bot.reset_history()

    assert bot.chat_history == bot.system_prompt + bot.example_conversation