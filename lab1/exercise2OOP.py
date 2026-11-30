#Perceptron learning of OR gate - OOP implementation
import numpy as np
import matplotlib.pyplot as plt

X = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
Y_OR = np.array([1, 1, 1, 0])

class perceptron:
    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.weights = np.zeros(n_inputs)
        self.bias = 0.0
    def out(self, X):
        z = np.dot(X, self.weights) + self.bias
        return np.where(z >= 0, 1, 0)
    def learn(self, X, Y, eta=0.1, epochs=10):
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            for x, y in zip(X, Y):
                y_hat = self.out(x)
                error = y - y_hat
                self.weights += eta * error * x
                self.bias += eta * error
    def plot_boundary(self, X, Y, title="Perceptron Decision Boundary"):
        if self.n_inputs != 2:
            raise ValueError("plot_boundary only supports 2 inputs.")

        x1_grid = np.linspace(-0.5, 1.5, 100)
        x2_grid = np.linspace(-0.5, 1.5, 100)
        XX1, XX2 = np.meshgrid(x1_grid, x2_grid)

        Z = (self.weights[0] * XX1 + self.weights[1] * XX2 + self.bias >= 0).astype(int)

        plt.figure(figsize=(6, 5))
        plt.contourf(XX1, XX2, Z, alpha=0.3, cmap="coolwarm")

        for x, y in zip(X, Y):
            if y == 1:
                plt.plot(x[0], x[1], 'ro')
            else:
                plt.plot(x[0], x[1], 'bo')

        plt.title(title)
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.grid()
        plt.show()

P = perceptron(2)
print(P.n_inputs)
print(P.weights)
print(P.bias)
print(P.out(X))
P.learn(X, Y_OR, eta=0.1, epochs=20)
print(P.weights)
print(P.bias)
P.plot_boundary(X, Y_OR, title="OR Gate Decision Boundary")