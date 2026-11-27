import matplotlib.pyplot as plt

def plot_errors(errors):
    epochs = range(1, len(errors) + 1)

    plt.figure()
    plt.plot(epochs, errors, marker="o")
    plt.xlabel("Эпоха")
    plt.ylabel("Количество ошибок")
    plt.title("Ошибки при обучении")
    plt.xticks(epochs)
    plt.grid()
    plt.show()

def graph(X, y, model):
    plt.figure()

    for features, label in zip(X, y):
        color = "blue" if label == 0 else "orange"
        plt.scatter(features[0], features[1], color=color)

    w1 = model.w[0]
    w2 = model.w[1]
    bias = model.bias

    if w2 != 0:
        x1 = min(features[0] for features in X) - 1
        x2 = max(features[0] for features in X) + 1
        y1 = -(w1 * x1 + bias) / w2
        y2 = -(w1 * x2 + bias) / w2

        plt.plot([x1, x2], [y1, y2])

    elif w1 != 0:
        plt.axvline(x=-bias / w1)

    else:
        print("Разделяющей прямой нет")

    plt.xlabel("Первый признак")
    plt.ylabel("Второй признак")
    plt.title("Точки и граница решения")
    plt.grid()
    plt.show()