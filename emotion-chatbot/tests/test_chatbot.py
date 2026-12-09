import chatbot
from classifier import Prediction


class FakeClassifier:
    def __init__(self, confidence=0.9):
        self.confidence = confidence

    def classify_emotion(self, text):
        return Prediction("joy", self.confidence)


class FakeLanguageModel:
    def __init__(self, answer="How lovely! And then"):
        self.answer = answer

    def generate(self, system_prompt, user_prompt):
        return self.answer


def make_bot(confidence=0.9, answer="How lovely! And then"):
    return chatbot.EmotionChatbot(
        FakeClassifier(confidence), FakeLanguageModel(answer)
    )


def test_extracts_quoted_text():
    message = "My friend's text says 'i can't stop smiling'. What do you think?"
    assert make_bot().extract(message) == "i can't stop smiling"


def test_uses_language_model_for_reported_speech():
    bot = make_bot(answer="i got the job")
    assert bot.extract("He said i got the job") == "i got the job"


def test_ignores_made_up_extraction():
    message = "He said i got the job"
    assert make_bot(answer="something else").extract(message) == message


def test_reply_states_the_emotion_and_trims_the_response():
    reply = make_bot().reply("i am so happy")
    assert reply == "That sounds like joy to me (90% confident). How lovely!"

def test_unsure_when_confidence_is_low():
    assert make_bot(confidence=0.2).reply("hmm") == chatbot.UNSURE_REPLY


def test_crisis_message_gets_a_fixed_reply():
    assert make_bot().reply("I want to die") == chatbot.CRISIS_REPLY