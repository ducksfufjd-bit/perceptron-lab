"""Генерация двумерных точек и подготовка двух классов Iris."""

import random

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def generate_points(
    samples: int = 100, seed: int = 42
) -> tuple[list[list[float]], list[int]]:
    """Возвращает точки и метки, разделённые прямой x1 + x2 = 7."""
    random.seed(seed)

    X = []
    y = []

    for _ in range(samples):
        x1 = random.uniform(0, 10)
        x2 = random.uniform(0, 10)

        label = 1 if x1 + x2 >= 7 else 0

        X.append([x1, x2])
        y.append(label)

    return X, y


def prepare_iris() -> tuple[list[list[float]], list[list[float]], list[int], list[int]]:
    """Делит 100 цветков двух видов на обучающую и тестовую выборки."""
    iris = load_iris()

    X: list[list[float]] = iris.data[:100].tolist()
    y: list[int] = iris.target[:100].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test
