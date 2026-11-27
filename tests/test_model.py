"""Проверки базового поведения бинарного перцептрона."""

from perceptron_lab.model import Perceptron


def test_initial_weights() -> None:
    """Один нулевой вес на каждый входной признак."""
    model = Perceptron(n_features=4)

    assert model.w == [0, 0, 0, 0]


def test_activate_threshold() -> None:
    """На нулевом пороге начинается класс 1."""
    model = Perceptron(n_features=2)

    assert model.activate(-1) == 0
    assert model.activate(0) == 1
    assert model.activate(1) == 1


def test_predict_with_known_weights() -> None:
    """Прогноз учитывает оба признака и смещение."""
    model = Perceptron(n_features=2)
    model.w = [1, 1]
    model.bias = -7

    assert model.predict([1, 3]) == 0
    assert model.predict([6, 0]) == 0
    assert model.predict([0, 6]) == 0
    assert model.predict([4, 3]) == 1


def test_train_separates_points() -> None:
    """После обучения модель правильно разделяет все четыре точки."""
    model = Perceptron(n_features=2, epochs=10)
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 0, 1, 1]

    model.train(X, y)

    assert model.score(X, y) == 1.0
