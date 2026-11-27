"""Бинарный перцептрон с пороговой активацией."""

from collections.abc import Sequence


class Perceptron:
    """Обучает линейный классификатор для классов 0 и 1."""

    def __init__(
        self, n_features: int, learning_rate: float = 0.1, epochs: int = 100
    ) -> None:
        """Инициализирует веса, смещение и параметры обучения."""
        self.w = [0.0] * n_features
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.errors: list[int] = []

    def activate(self, score: float) -> int:
        """Преобразует взвешенную сумму в метку класса."""
        return 1 if score >= 0 else 0

    def predict(self, features: Sequence[float]) -> int:
        """Вычисляет класс одного объекта с текущими весами."""
        if len(features) != len(self.w):
            raise ValueError(
                "Количество признаков должно совпадать с количеством весов"
            )

        score = self.bias

        for i in range(len(self.w)):
            score += self.w[i] * features[i]
        return self.activate(score)

    def train(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        """Обновляет веса по ошибкам и сохраняет число ошибок каждой эпохи."""
        if len(X) == 0:
            raise ValueError("Нет примеров для обучения")

        if len(X) != len(y):
            raise ValueError("Количество примеров и меток должно совпадать")

        for label in y:
            if label not in (0, 1):
                raise ValueError("Метки классов должны быть 0 или 1")

        self.errors = []

        for epoch in range(self.epochs):
            mistakes = 0

            for features, label in zip(X, y):
                prediction = self.predict(features)
                error = label - prediction

                if error != 0:
                    mistakes += 1

                for i in range(len(self.w)):
                    self.w[i] += self.learning_rate * error * features[i]

                self.bias += self.learning_rate * error

            self.errors.append(mistakes)
            print("Эпоха:", epoch + 1, "Ошибок:", mistakes)

            if mistakes == 0:
                break
        else:
            print("Исчерпан лимит эпох")

    def score(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        """Возвращает долю правильных прогнозов для переданных объектов."""
        if len(X) == 0:
            raise ValueError("Нет примеров для проверки точности")

        if len(X) != len(y):
            raise ValueError("Количество примеров и меток должно совпадать")

        correct = 0

        for features, label in zip(X, y):
            prediction = self.predict(features)

            if prediction == label:
                correct += 1

        return correct / len(X)
