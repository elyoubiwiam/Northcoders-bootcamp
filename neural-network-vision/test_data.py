import numpy as np
from data import (
    generate_blank,
    generate_horizontal_line,
    generate_vertical_line,
    generate_diagonal_line,
    generate_image_dataset,
)

def test_generate_image_dataset_has_correct_shapes():
    X, y = generate_image_dataset(samples_per_class=3)

    assert X.shape == (12, 64)
    assert y.shape == (12,)


def test_generate_image_dataset_defaults_to_100_samples_per_class():
    X, y = generate_image_dataset()

    assert X.shape == (400, 64)
    assert y.shape == (400,)


def test_generate_image_dataset_has_equal_samples_for_each_label():
    X, y = generate_image_dataset(samples_per_class=5)

    for label in range(4):
        assert np.sum(y == label) == 5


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

    for image in X[y == 3]:
        grid = image.reshape(8, 8)
        assert grid.sum() == 8
        assert not np.any(np.all(grid == 1, axis=0))
        assert not np.any(np.all(grid == 1, axis=1))


def test_generate_vertical_line_picks_different_columns():
    columns = set()

    for _ in range(100):
        image = generate_vertical_line()
        columns.add(int(np.argmax(image.sum(axis=0))))

    assert len(columns) > 1

def test_generate_diagonal_line_is_a_diagonal():
    image = generate_diagonal_line()

    is_main_diagonal = np.array_equal(image, np.eye(8, dtype=int))
    is_anti_diagonal = np.array_equal(image, np.fliplr(np.eye(8, dtype=int)))

    assert image.shape == (8, 8)
    assert is_main_diagonal or is_anti_diagonal


def test_generate_diagonal_line_uses_both_directions():
    directions = set()

    for _ in range(100):
        image = generate_diagonal_line()
        directions.add(int(image[0, 0]))

    assert directions == {0, 1}