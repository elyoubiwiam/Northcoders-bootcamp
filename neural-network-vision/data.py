import numpy as np


def generate_blank():
    return np.zeros((8, 8), dtype=int)


def generate_horizontal_line():
    image = np.zeros((8, 8), dtype=int)
    row = np.random.randint(0, 8)
    image[row, :] = 1
    return image

def generate_image_dataset(samples_per_class=100):
    generators = [
        generate_blank,
        generate_horizontal_line,
        generate_vertical_line,
        generate_diagonal_line,
    ]
    X = []
    y = []

    for label, generator in enumerate(generators):
        for _ in range(samples_per_class):
            X.append(generator().flatten())
            y.append(label)

    return np.array(X), np.array(y)

def generate_vertical_line():
    image = np.zeros((8, 8), dtype=int)
    column = np.random.randint(0, 8)
    image[:, column] = 1
    return image

def generate_diagonal_line():
    image = np.eye(8, dtype=int)

    if np.random.rand() < 0.5:
        image = np.fliplr(image)

    return image.copy()