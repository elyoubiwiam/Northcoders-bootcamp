from model import build_model


def test_build_model_output_matches_number_of_classes():
    model = build_model(num_classes=4)

    assert model.output_shape == (None, 4)