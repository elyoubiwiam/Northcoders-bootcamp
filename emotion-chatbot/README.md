# Emotion Chatbot

A bootcamp project that uses the Emotion dataset to build a chatbot that responds to how a message feels. It downloads and cleans the data, trains a classifier and wraps it in a chatbot.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data

```bash
python ingest.py           # reuses data/raw_dataset.csv if it already exists
python ingest.py --force   # downloads the dataset again
```

The script creates two files:

- `data/raw_dataset.csv`: the data as downloaded
- `data/cleaned_dataset.csv`: the cleaned data

The cleaned file has the columns `text`, `label`, `split` and `label_name`. Cleaning removes extra spaces, empty rows and duplicate rows with the same text and label.

Set the `DATA_DIR` environment variable to save the files somewhere else.

## Train the model

Run `ingest.py` first, then:

```bash
python train_model.py
```

This compares Naive Bayes and Logistic Regression on the validation set, keeps the one with the best macro F1, reports its results on the test set and saves it to `models/trained_model.pkl`.

Random Forest was also tried. It scored about the same as Logistic Regression on validation (macro F1 of 0.849 against 0.845), so I left it out in favour of the simpler model, which also had better recall.

To load data from somewhere else:

```bash
python train_model.py --data s3://your-bucket/cleaned_dataset.csv
```

S3 access needs your AWS credentials to be set up. You can also set the `CLEANED_DATA_PATH` and `MODEL_PATH` environment variables.

The saved model takes raw text:

```python
import pickle

with open("models/trained_model.pkl", "rb") as f:
    model = pickle.load(f)

print(model.predict(["i can't stop smiling today"]))
```

Only load pickle files you trust, and keep `preprocess.py` next to your code because the model needs it.

## Try it out

Train the model first, then:

```bash
python simple_interface.py
```

Type a sentence to see the predicted emotion and how confident the model is. Type `exit` or `quit` to stop. Add `--debug` to see the score for every emotion, or `--model` to load a different model file.

To use the classifier in your own code:

```python
from classifier import EmotionClassifier

classifier = EmotionClassifier("models/trained_model.pkl")
print(classifier.classify_emotion("i can't stop smiling today"))
```

### Known limitations

The model struggles with negation. Marking the word after "not" made it less likely to read "i am not happy at all" as joy, but it still doesn't recognise it as sadness. The interface says it is unsure when confidence is below 40%.

## Chatbot

```bash
python chatbot_interface.py
```

The first run downloads TinyLlama (about 2 GB), so it takes a while. Type a message, or quote one you want checked:

```text
You: My friend texted me 'i can't stop smiling today'. How are they feeling?
```

Type `exit` or `quit` to stop, or add `--debug` to see which text was classified.

How it works:

1. Quoted text is picked out directly. If a message reports what someone said without quotes, TinyLlama tries to extract it.
2. The classifier predicts the emotion.
3. TinyLlama writes a short reply. The sentence naming the emotion is added by the code, so it always matches the classifier.

TinyLlama is a small model, so its replies can be odd or inaccurate. Messages that mention self-harm or suicide get a fixed reply with a helpline instead. This is a simple keyword check and will miss some messages, so the chatbot is not suitable for support of any kind.

## Extra features

**Confidence:** every reply that names an emotion shows how confident the classifier is.

**Styles:** choose how the chatbot talks with `--style`. The options are `friendly` (default), `formal`, `enthusiastic` and `concise`.

```bash
python chatbot_interface.py --style formal
```

**Files:** classify many messages at once from a `.txt` file (one message per line) or a `.csv` file with a `text` column. This does not load TinyLlama.

```bash
python chatbot_interface.py --file input.txt
```

## History: 

Chats are saved with timestamps to `logs/history.log`, which stays on your computer and is not committed to git. Messages caught by the crisis check are not saved. 

## Memory through RAG

On startup the chatbot reads the `.txt` files in `knowledge/`, splits them into overlapping chunks of about 100 words and embeds them with `all-MiniLM-L6-v2`. For each message it finds the three closest chunks and gives them to TinyLlama along with the message and the predicted emotion.

```bash
python chatbot_interface.py --knowledge knowledge --debug
```

`--knowledge` takes a single `.txt` file or a folder. `--debug` shows which chunks were retrieved. The included notes are short general guidance written for this project, not professional advice.

## Tests

## Tests

```bash
pytest
```

The tests are in `tests/`. Most use small fake models, so they run quickly. Two sets use the real ones and are skipped if they are missing: `test_model.py` needs a trained model in `models/`, and `test_semantic_search.py` needs `sentence-transformers`.

GitHub Actions runs the tests on every push that changes this project. The real model and semantic search tests are skipped there.

## Running on AWS Lambda

The entry point is `ingest.handler`. Set `DATA_DIR=/tmp/data` and `HF_HOME=/tmp/huggingface`, because Lambda only allows writing to `/tmp`. Files there are temporary, and uploading to S3 is not implemented yet.

## Dataset and citation

This project uses the [Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion), introduced by Saravia et al. (2018). It is licensed for educational and research purposes only.

Saravia, Elvis, Liu, Hsien-Chi Toby, Huang, Yen-Hao, Wu, Junlin, and Chen, Yi-Shin.
CARER: Contextualized Affect Representations for Emotion Recognition.
Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, 2018.
[Link to paper](https://www.aclweb.org/anthology/D18-1404)