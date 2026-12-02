import numpy as np
from data import (
    generate_blank,
    generate_horizontal_line,
    generate_vertical_line,
    generate_image_dataset,
)

def test_generate_image_dataset_has_correct_shapes():
    X, y = generate_image_dataset(samples_per_class=3)

    assert X.shape == (9, 64)
    assert y.shape == (9,)


def test_generate_image_dataset_defaults_to_100_samples_per_class():
    X, y = generate_image_dataset()

    assert X.shape == (300, 64)
    assert y.shape == (300,)


def test_generate_image_dataset_has_equal_samples_for_each_label():
    X, y = generate_image_dataset(samples_per_class=5)

    assert np.sum(y == 0) == 5
    assert np.sum(y == 1) == 5
    assert np.sum(y == 2) == 5


def test_generate_image_dataset_labels_match_images():
    X, y = generate_image_dataset(samples_per_class=5)

    for image in X[y == 0]:
        assert np.all(image == 0)

    for image in X[y == 1]:
        grid = image.reshape(8, 8)
        assert grid.sum() == 8
        assert np.any(np.all(grid == 1, axis=1))

    for image in X[y == 2]:
        grid = image.reshape(8, 8)
        assert grid.sum() == 8
        assert np.any(np.all(grid == 1, axis=0))

def test_generate_vertical_line_has_exactly_one_filled_column():
    image = generate_vertical_line()

    filled_columns = np.all(image == 1, axis=0)

    assert image.shape == (8, 8)
    assert filled_columns.sum() == 1
    assert image.sum() == 8


def test_generate_vertical_line_picks_different_columns():
    columns = set()

    for _ in range(100):
        image = generate_vertical_line()
        columns.add(int(np.argmax(image.sum(axis=0))))

    assert len(columns) > 1