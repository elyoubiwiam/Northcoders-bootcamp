import pandas as pd

import ingest


def make_df(texts, labels):
    return pd.DataFrame({"text": texts, "label": labels})


def test_clean_removes_extra_spaces():
    result = ingest.clean(make_df(["  i feel   great  "], [1]))
    assert result["text"].tolist() == ["i feel great"]


def test_clean_drops_empty_and_missing_text():
    result = ingest.clean(make_df(["hello", "   ", None], [1, 0, 2]))
    assert result["text"].tolist() == ["hello"]


def test_clean_drops_duplicates():
    result = ingest.clean(make_df(["so happy", "so happy "], [1, 1]))
    assert len(result) == 1


def test_clean_adds_label_names():
    result = ingest.clean(make_df(["a", "b"], [0, 5]))
    assert result["label_name"].tolist() == ["sadness", "surprise"]


def test_clean_does_not_change_input():
    df = make_df(["  hi  "], [1])
    ingest.clean(df)
    assert df["text"].tolist() == ["  hi  "]


def test_save_creates_folder(tmp_path):
    path = tmp_path / "new_folder" / "file.csv"
    ingest.save(make_df(["hi"], [1]), path)
    assert path.exists()


def test_load_raw_uses_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "raw.csv"
    make_df(["saved"], [1]).to_csv(path, index=False)

    def fail():
        raise AssertionError("should not download")

    monkeypatch.setattr(ingest, "download", fail)
    assert ingest.load_raw(path)["text"].tolist() == ["saved"]


def test_load_raw_downloads_when_forced(tmp_path, monkeypatch):
    path = tmp_path / "raw.csv"
    make_df(["old"], [1]).to_csv(path, index=False)
    monkeypatch.setattr(ingest, "download", lambda: make_df(["new"], [1]))
    assert ingest.load_raw(path, force=True)["text"].tolist() == ["new"]