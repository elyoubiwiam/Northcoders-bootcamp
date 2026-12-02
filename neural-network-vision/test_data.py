import numpy as np
from data import generate_blank, generate_horizontal_line, generate_image_dataset

def test_generate_blank_is_8_by_8_of_zeros():
    image = generate_blank()

    assert image.shape == (8, 8)
    assert np.all(image == 0)


def test_generate_horizontal_line_has_exactly_one_filled_row():
    image = generate_horizontal_line()

    filled_rows = np.all(image == 1, axis=1)

    assert image.shape == (8, 8)
    assert filled_rows.sum() == 1
    assert image.sum() == 8


def test_generate_horizontal_line_picks_different_rows():
    rows = set()

    for _ in range(100):
        image = generate_horizontal_line()
        rows.add(int(np.argmax(image.sum(axis=1))))

    assert len(rows) > 1

def test_generate_image_dataset_has_correct_shapes():
    X, y = generate_image_dataset(samples_per_class=3)

    assert X.shape == (6, 64)
    assert y.shape == (6,)


def test_generate_image_dataset_defaults_to_100_samples_per_class():
    X, y = generate_image_dataset()

    assert X.shape == (200, 64)
    assert y.shape == (200,)


def test_generate_image_dataset_has_equal_samples_for_each_label():
    X, y = generate_image_dataset(samples_per_class=5)

    assert np.sum(y == 0) == 5
    assert np.sum(y == 1) == 5


def test_generate_image_dataset_labels_match_images():
    X, y = generate_image_dataset(samples_per_class=5)

    blank_images = X[y == 0]
    line_images = X[y == 1]

    assert np.all(blank_images == 0)
    assert np.all(line_images.sum(axis=1) == 8)