import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-2, 2, 401)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

def softplus(x):
    return np.log(1 + np.exp(x))

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

plt.figure(figsize=(12, 8))
plt.subplot(3,2,1)
plt.plot(x, sigmoid(x), 'b-')
plt.title("Sigmoid Function")
plt.xlabel("x")
plt.ylabel("sigma(x)")
plt.grid()
plt.subplot(3,2,2)
plt.plot(x, tanh(x), 'r-')
plt.title("Tanh Function")
plt.xlabel("x")
plt.ylabel("tanh(x)")
plt.grid()
plt.subplot(3,2,3)
plt.plot(x, relu(x), 'g-')
plt.title("ReLU Function")
plt.xlabel("x")
plt.ylabel("ReLU(x)")
plt.grid()
plt.subplot(3,2,4)
plt.plot(x, leaky_relu(x), 'm-')
plt.title("Leaky ReLU Function")
plt.xlabel("x")
plt.ylabel("Leaky ReLU(x)")
plt.grid()
plt.subplot(3,2,5)
plt.plot(x, softplus(x), 'c-')
plt.title("Softplus Function")
plt.xlabel("x")
plt.ylabel("Softplus(x)")
plt.grid()
plt.subplot(3,2,6)
plt.plot(x, elu(x), 'y-')
plt.title("ELU Function")
plt.xlabel("x")
plt.ylabel("ELU(x)")
plt.grid()
plt.show()
#Print all in same plot
plt.figure(figsize=(8, 6))
plt.plot(x, sigmoid(x), 'b-', label="Sigmoid")
plt.plot(x, tanh(x), 'r-', label="Tanh")
plt.plot(x, relu(x), 'g-', label="ReLU")    
plt.plot(x, leaky_relu(x), 'm-', label="Leaky ReLU")
plt.plot(x, softplus(x), 'c-', label="Softplus")
plt.plot(x, elu(x), 'y-', label="ELU")
plt.title("Activation Functions")
plt.xlabel("x")
plt.ylabel("Activation")
plt.grid()
plt.legend()
plt.show()
