import numpy as np
from display import image_to_text


def test_image_to_text_draws_filled_pixels_as_hashes():
    image = np.zeros(64, dtype=int)
    image[8:16] = 1

    lines = image_to_text(image).split("\n")

    assert len(lines) == 10
    assert lines[1] == "|        |"
    assert lines[2] == "|########|"