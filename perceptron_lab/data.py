import random
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def generate_points(samples=100, seed=42):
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

def prepare_iris():
    iris = load_iris()

    X = iris.data[:100].tolist()
    y = iris.target[:100].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test