"""Chatbot logic: extract the text, classify it and write a reply."""

import json
import logging
import re

logger = logging.getLogger(__name__)
history = logging.getLogger("history")

MIN_CONFIDENCE = 0.4

# Double quotes, or single quotes that aren't apostrophes inside a word.
QUOTED = re.compile(r'["“](.+?)["”]|(?<!\w)[\'‘](.+)[\'’](?!\w)')
REPORTED = re.compile(
    r"\b(said|says|wrote|writes|texted|sent|message[ds]?)\b", re.IGNORECASE
)
CRISIS = re.compile(
    r"\b(kill(ing)? myself|suicid\w*|end(ing)? my life|want to die|"
    r"(hurt|harm)(ing)? myself|self[- ]harm\w*)",
    re.IGNORECASE,
)

CRISIS_REPLY = (
    "I'm really sorry you're going through this. I'm only a small practice "
    "chatbot, so please talk to someone who can help. In the UK you can call "
    "Samaritans free on 116 123, at any time. If you're in danger now, call 999."
)
UNSURE_REPLY = "I'm not sure how that one feels. Could you tell me a bit more?"

EXTRACT_PROMPT = (
    "You copy out the message that someone is quoting. Reply with only that "
    "message, using exactly the same words."
)
STYLES = {
    "friendly": "You are a warm, friendly assistant.",
    "formal": "You are a polite, formal assistant. Do not use slang.",
    "enthusiastic": "You are an extremely enthusiastic, upbeat but kind assistant.",
    "concise": "You are a calm assistant who uses as few words as possible.",
}
LENGTH_RULE = "Reply in one or two short sentences."
CONTEXT_RULE = "Use the context only if it fits what the person wrote."


class EmotionChatbot:
    def __init__(self, classifier, language_model, style="friendly", retriever=None):
        self._classifier = classifier
        self._language_model = language_model
        self._retriever = retriever
        self._reply_prompt = f"{STYLES[style]} {LENGTH_RULE}"
        if retriever:
            self._reply_prompt += f" {CONTEXT_RULE}"

    def extract(self, message):
        """Find the part of the message that should be classified."""
        quoted = QUOTED.search(message)
        if quoted:
            return quoted.group(1) or quoted.group(2)

        if REPORTED.search(message):
            answer = self._language_model.generate(EXTRACT_PROMPT, message)
            answer = answer.strip(" \"'")
            # Only trust the answer if it really is part of the message.
            if len(answer.split()) > 1 and answer.lower() in message.lower():
                return answer

        return message

    def reply(self, message):
        """Return the chatbot's reply to one message and record it."""
        if CRISIS.search(message):
            return CRISIS_REPLY  # deliberately not saved to the history file

        answer, prediction = self._answer(message)
        record = {"input": message, "emotion": None, "confidence": None}
        if prediction:
            record["emotion"] = prediction.emotion
            record["confidence"] = round(prediction.confidence, 3)
        record["reply"] = answer
        history.info(json.dumps(record))
        return answer

    def _answer(self, message):
        text = self.extract(message)
        logger.debug("Classifying: %r", text)
        prediction = self._classifier.classify_emotion(text)
        if prediction is None or prediction.confidence < MIN_CONFIDENCE:
            return UNSURE_REPLY, prediction

        response = self._language_model.generate(
            self._reply_prompt, self._build_prompt(message, prediction.emotion)
        )
        opening = (
            f"That sounds like {prediction.emotion} to me "
            f"({prediction.confidence:.0%} confident)."
        )
        return f"{opening} {end_at_sentence(response)}".strip(), prediction

    def _build_prompt(self, message, emotion):
        """Put the message, its emotion and any retrieved context together."""
        parts = [f'Someone wrote: "{message}"', f"The feeling in it is {emotion}."]
        if self._retriever:
            # Adding the emotion helps to find the matching advice.
            chunks = self._retriever.search(f"{emotion}: {message}")
            parts.append("Context:\n" + "\n".join(chunks))
        parts.append("Reply kindly to them.")
        return "\n".join(parts)


def end_at_sentence(text):
    """Cut off a reply that stops halfway through a sentence."""
    last = max(text.rfind(mark) for mark in ".!?")
    return text[: last + 1] if last >= 0 else ""