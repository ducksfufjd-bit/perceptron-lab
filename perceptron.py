"""Запуск экспериментов перцептрона на точках и цветках Iris."""

import argparse
import math

from perceptron_lab.data import generate_points, prepare_iris
from perceptron_lab.model import Perceptron
from perceptron_lab.plotting import graph, plot_errors


def run_points(samples: int, learning_rate: float, epochs: int) -> None:
    """Обучить модель на случайных точках и показать результаты."""
    X, y = generate_points(samples=samples, seed=42)
    model = Perceptron(n_features=2, learning_rate=learning_rate, epochs=epochs)
    model.train(X, y)
    print(f"Точность на обучающих точках: {model.score(X, y):.1%}")

    X_test = [[1, 3], [6, 2], [4, 5], [5, 0]]
    y_test = [0, 1, 1, 0]
    print(f"Точность на четырёх проверочных точках: {model.score(X_test, y_test):.1%}")
    graph(X, y, model)
    plot_errors(model.errors)


def run_iris() -> None:
    """Проверить перцептрон на двух классах Iris."""
    X_train, X_test, y_train, y_test = prepare_iris()
    model = Perceptron(n_features=4, learning_rate=0.1, epochs=100)
    model.train(X_train, y_train)
    print(f"Точность на обучающих цветках: {model.score(X_train, y_train):.1%}")
    print(f"Точность на проверочных цветках: {model.score(X_test, y_test):.1%}")


def main() -> None:
    """Прочитать аргументы и запустить оба эксперимента."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100, help="количество точек")
    parser.add_argument(
        "--lr", type=float, default=0.1, help="скорость обучения на точках"
    )
    parser.add_argument("--epochs", type=int, default=100, help="лимит эпох для точек")
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples должно быть положительным целым числом")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr должно быть положительным конечным числом")
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным целым числом")

    run_points(args.samples, args.lr, args.epochs)
    run_iris()


if __name__ == "__main__":
    main()
