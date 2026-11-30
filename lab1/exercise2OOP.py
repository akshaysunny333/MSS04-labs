#Perceptron learning of OR gate - OOP implementation
import numpy as np
import matplotlib.pyplot as plt


class Perceptron:
    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.weights = np.zeros(n_inputs, dtype=float)
        self.bias = 0.0

    def out(self, X):
        z = np.dot(X, self.weights) + self.bias
        return np.where(z >= 0, 1, 0)

    def learn(self, X, Y, eta=0.1, epochs=10):
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            for x, y in zip(X, Y):
                y_hat = self.out(x)
                error = y - y_hat
                print(f"Input: {x}, Predicted: {y_hat}, Actual: {y}, Error: {error}")
                if y == 1 and y_hat == 0:
                    self.weights += eta * x
                    self.bias += eta
                elif y == 0 and y_hat == 1:
                    self.weights -= eta * x
                    self.bias -= eta
                print(f"Updated weights: {self.weights}, Updated bias: {self.bias}")
            updated_y_hat = self.out(X)
            print(f"Updated predictions after epoch {epoch + 1}: {updated_y_hat}")
            print("-" * 22)

    def plot_boundary(self, X, Y, title="Perceptron Decision Boundary"):
        if self.n_inputs != 2:
            raise ValueError("plot_boundary only supports 2 inputs.")

        x1_grid = np.linspace(-0.5, 1.5, 100)
        x2_grid = np.linspace(-0.5, 1.5, 100)
        XX1, XX2 = np.meshgrid(x1_grid, x2_grid)

        Z = (self.weights[0] * XX1 + self.weights[1] * XX2 + self.bias >= 0).astype(int)

        plt.figure(figsize=(6, 5))
        plt.contourf(XX1, XX2, Z, levels=[-0.5, 0.5, 1.5], vmin=0, vmax=1, alpha=0.3, cmap="coolwarm_r")

        for x, y in zip(X, Y):
            if y == 1:
                plt.plot(x[0], x[1], 'bo')
            else:
                plt.plot(x[0], x[1], 'ro')

        plt.title(title)
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.grid()
        plt.show()


X = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
Y_OR = np.array([1, 1, 1, 0])

P = Perceptron(2)
print(f"Inputs: {P.n_inputs}")
print(f"Initial weights: {P.weights}, Initial bias: {P.bias}")
print(f"Initial predictions: {P.out(X)}")

P.learn(X, Y_OR, eta=0.1, epochs=10)
print(f"Learned weights: {P.weights}, Learned bias: {P.bias}")

P.plot_boundary(X, Y_OR, title="OR Gate Decision Boundary")