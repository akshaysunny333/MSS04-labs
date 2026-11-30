import numpy as np
import matplotlib.pyplot as plt

def H(z):
    return 1 if z >= 0 else 0

def output(x, w, b):
    z = np.dot(w, x) + b
    return H(z)

def p_learn(X, Y, w, b, eta, epochs):
    w = np.array(w, dtype=float)
    b = float(b)
    
    for epoch in range(epochs):
        for i in range(len(X)):
            y_hat = output(X[i], w, b)
            error = Y[i] - y_hat
            w = w + eta * error * X[i]
            b = b + eta * error
            
    return w, b

def plot_boundary(X, Y, w, b, title="Perceptron Decision Boundary"):
    x1_grid = np.linspace(-0.5, 1.5, 100)
    x2_grid = np.linspace(-0.5, 1.5, 100)
    XX1, XX2 = np.meshgrid(x1_grid, x2_grid)
    
    Z = (w[0] * XX1 + w[1] * XX2 + b >= 0).astype(int)
    
    plt.figure(figsize=(6, 5))
    plt.contourf(XX1, XX2, Z, alpha=0.3, cmap="coolwarm")
    
    for i in range(len(X)):
        if Y[i] == 1:
            plt.plot(X[i][0], X[i][1], 'ro')
        else:
            plt.plot(X[i][0], X[i][1], 'bo')
            
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid()
    plt.show()

X = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
Y_OR = np.array([1, 1, 1, 0])

w_init = np.array([0.0, 0.0])
b_init = 0.0
eta = 0.1
epochs = 20

w_or, b_or = p_learn(X, Y_OR, w_init, b_init, eta, epochs)
print(f"Learned weights: {w_or}, bias: {b_or}")

plot_boundary(X, Y_OR, w_or, b_or, title="OR Gate Decision Boundary")