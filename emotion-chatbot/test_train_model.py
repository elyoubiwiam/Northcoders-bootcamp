import pickle

import pandas as pd

import train_model
from preprocess import normalise


def make_data():
    rows = []
    for split in ("train", "validation", "test"):
        for text, label in [("i feel happy", "joy"), ("i feel sad", "sadness")]:
            rows += [{"text": text, "label_name": label, "split": split}] * 3
    return pd.DataFrame(rows)


def test_normalise_matches_dataset_style():
    assert normalise("I Didn't") == "i didnt"
    assert normalise("can’t") == "cant"


def test_split_data():
    train, validation, test = train_model.split_data(make_data())
    assert len(train) == len(validation) == len(test) == 6


def test_main_saves_a_working_model(tmp_path):
    data_path = tmp_path / "data.csv"
    model_path = tmp_path / "models" / "model.pkl"
    make_data().to_csv(data_path, index=False)

    train_model.main(str(data_path), model_path)

    with model_path.open("rb") as f:
        model = pickle.load(f)
    assert model.predict(["so happy"])[0] == "joy"