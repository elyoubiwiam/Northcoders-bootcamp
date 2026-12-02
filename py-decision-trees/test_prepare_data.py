import pandas as pd
from prepare_data import load_features_and_target


def make_df():
    return pd.DataFrame({
        "age": [30, 40, 50],
        "favourite_colour": [1, 0, 2],
        "personality": [0, 1, 0],
    })


def test_y_is_personality_column():
    X, y = load_features_and_target(make_df())
    assert list(y) == [0, 1, 0]


def test_x_does_not_contain_personality():
    X, y = load_features_and_target(make_df())
    assert "personality" not in X.columns


def test_x_keeps_all_other_columns():
    X, y = load_features_and_target(make_df())
    assert list(X.columns) == ["age", "favourite_colour"]


def test_x_and_y_have_same_number_of_rows():
    X, y = load_features_and_target(make_df())
    assert len(X) == len(y)