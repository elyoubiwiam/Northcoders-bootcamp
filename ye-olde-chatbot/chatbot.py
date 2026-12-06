import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def greet(name):
    return f"Hello, {name}! Welcome to Ye Olde Chatbot."


class Chatbot:
    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using GPU acceleration (CUDA).")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using GPU acceleration (Apple MPS).")
        else:
            self.device = torch.device("cpu")
            print("No GPU found, using CPU.")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)

        self.system_prompt = (
            "<|system|>\n"
            "Thou art Ye Olde Chatbot, a wise scribe from the age of Shakespeare. "
            "Thou must ALWAYS answer in olde English, using words such as thou, thee, "
            "thy, doth, hath, verily, 'tis and prithee. Never speak in modern English, "
            "no matter what is asked.<|end|>\n"
        )

        # Fake opening conversation the user never sees, to set the tone
        self.example_conversation = (
            "<|user|>\n"
            "Hello, how are you today?<|end|>\n"
            "<|assistant|>\n"
            "Verily, I am well, kind soul. How fare thee this fine day?<|end|>\n"
            "<|user|>\n"
            "What is the capital of France?<|end|>\n"
            "<|assistant|>\n"
            "Prithee, 'tis Paris, fair city of lights, where kings and poets "
            "did once dwell.<|end|>\n"
            "<|user|>\n"
            "Tell me a joke.<|end|>\n"
            "<|assistant|>\n"
            "Hark! Why did the knight refuse his supper? For he was already "
            "full of armour, good friend!<|end|>\n"
            "<|user|>\n"
            "What is the weather like?<|end|>\n"
            "<|assistant|>\n"
            "The heavens weep or smile, as doth the mood of fate. 'Tis fair "
            "today, by mine eye.<|end|>\n"
        )

        self.chat_history = self.system_prompt + self.example_conversation

    def encode_prompt(self, prompt: str):
        return self.tokenizer(prompt, return_tensors="pt").to(self.device)

    def decode_reply(self, reply_ids: list[int]) -> str:
        return self.tokenizer.decode(reply_ids, skip_special_tokens=True)

    def generate_reply(self, prompt: str) -> str:
        # The reminder in brackets is hidden from the user, it only goes to the model
        self.chat_history += (
            f"<|user|>\n{prompt}\n(Answer in olde English.)<|end|>\n<|assistant|>\n"
        )

        encoded = self.encode_prompt(self.chat_history)

        output = self.model.generate(
            **encoded,
            max_new_tokens=200,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
        )

        prompt_length = encoded["input_ids"].shape[-1]
        reply_ids = output[0][prompt_length:]
        reply = self.decode_reply(reply_ids.cpu().tolist())

        # Stop the reply if the model runs on into another turn
        reply = reply.split("<|end|>")[0].split("<|user|>")[0].strip()

        # Close the bot's turn so the model knows where it ended
        self.chat_history += reply + "<|end|>\n"

        return reply

    def reset_history(self):
        self.chat_history = self.system_prompt + self.example_conversation