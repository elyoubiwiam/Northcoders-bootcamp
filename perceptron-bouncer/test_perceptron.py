import numpy as np
from perceptron import Perceptron


def test_perceptron_init():
    p = Perceptron(input_size=3)

    assert isinstance(p.weights, np.ndarray)
    assert p.weights.shape == (3,)
    assert np.all(p.weights == 0.0)

    assert p.learning_rate == 0.1

    assert p.bias == 0.0


def test_perceptron_init_custom_values():
    p = Perceptron(input_size=5, learning_rate=0.5)

    assert p.weights.shape == (5,)
    assert p.learning_rate == 0.5

def test_sigmoid_of_zero_is_half():
    p = Perceptron(input_size=3)

    assert np.isclose(p.sigmoid(0), 0.5), "Sigmoid(0) should be 0.5"


def test_sigmoid_of_large_positive_approaches_one():
    p = Perceptron(input_size=3)

    assert np.isclose(p.sigmoid(100), 1.0, atol=1e-6), "Sigmoid(100) should approach 1"


def test_sigmoid_of_large_negative_approaches_zero():
    p = Perceptron(input_size=3)

    assert np.isclose(p.sigmoid(-100), 0.0, atol=1e-6), "Sigmoid(-100) should approach 0"


def test_sigmoid_handles_array_input():
    p = Perceptron(input_size=3)
    input_array = np.array([0, 1, -1])

    output = p.sigmoid(input_array)
    expected = 1 / (1 + np.exp(-input_array))

    assert np.allclose(output, expected), "Sigmoid should handle vector input correctly"

def test_predict_probability_single_input_returns_valid_probability():
    p = Perceptron(input_size=2)
    p.weights = np.array([0.5, -0.5])
    p.bias = 0.0

    result = p.predict_probability(np.array([1, 1]))

    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


def test_predict_probability_batch_input_returns_array_of_probabilities():
    p = Perceptron(input_size=2)
    p.weights = np.array([0.5, -0.5])
    p.bias = 0.0

    result = p.predict_probability(np.array([[1, 1], [0, 0]]))

    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
    assert np.all(result >= 0) and np.all(result <= 1)


def test_predict_probability_is_half_when_weighted_sum_is_zero():
    p = Perceptron(input_size=2)
    p.weights = np.array([0.5, -0.5])
    p.bias = 0.0

    result = p.predict_probability(np.array([1, 1]))

    assert np.isclose(result, 0.5)


def test_predict_returns_one_when_bias_pushes_output_high():
    p = Perceptron(input_size=2)
    p.weights = np.array([10, 10])
    p.bias = 5.0

    result = p.predict(np.array([1, 0]))

    assert result == 1


def test_predict_returns_zero_when_bias_pushes_output_low():
    p = Perceptron(input_size=2)
    p.weights = np.array([10, 10])
    p.bias = -15.0

    result = p.predict(np.array([1, 0]))

    assert result == 0