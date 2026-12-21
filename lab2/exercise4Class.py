import numpy as np 

def sigmoid(x):
    return 1/(1+np.exp(-x))

def output(x):
    a = x
    for layer in layer_list:
        a = layer.activations(a)
    print(f"x = {x}, y = {a}")

class layer():
    def __init__(self, n_inputs, n_neurons):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.weights = np.zeros((n_neurons, n_inputs)) 
        self.biases = np.zeros(n_neurons)

    def activations(self, x):
        return sigmoid(np.dot(self.weights, x) + self.biases)

#(i)
print("\n(i)")
layer1 = layer(3, 1)
layer1.weights = np.array([-0.8, 0.5, 1])
layer1.biases = 2
x = np.array([1, -2, -1])
y = layer1.activations(x)
print(f"x = {x}, y = {y}")
x = np.array([0.8, 6.4, 3.4])
y = layer1.activations(x)
print(f"x = {x}, y = {y}")

#(ii)
print("\n(ii)")
layer1 = layer(3, 2)
layer1.weights = np.array([[0.8, -1, -0.4], [0.2,-2,-0.5]])
layer1.biases = np.array([2,1])
layer2 = layer(2, 1)
layer2.weights = np.array([2,3])
layer2.biases = np.array([-1])
layer_list = [layer1, layer2]
x1= np.array([0.4, -2.8, 1.2])
output(x1)
x2= np.array([-0.02, 0.05, -0.08])
output(x2)

#(iii)
print("\n(iii)")
layer1 = layer(2, 2)
layer1.weights = np.array([[1, -1], [-1, 1]])
layer1.biases = np.array([-1.2, -1.2])
layer2 = layer(2, 1)
layer2.weights = np.array([1, 1])
layer2.biases = -0.5
layer_list = [layer1, layer2]
x1 = np.array([1,1])
output(x1)
x2 = np.array([1,0])
output(x2)
x3 = np.array([0,1])
output(x3)
x4 = np.array([0,0])
output(x4)

#(iv)
print("\n(iv)")
layer1 = layer(2, 3)
layer1.weights = np.array([[0.1, 0.4], [-0.2, -0.5], [0.8, -1.2]])
layer1.biases = np.array([-2, 1.5, -1])
layer2 = layer(3, 1)
layer2.weights = np.array([-0.5, 0.8, -0.4])
layer2.biases = np.array([3])
layer_list = [layer1, layer2]
x1 = np.array([-3, 2])
x2 = np.array([1.22, -0.84])
x3 = np.array([18.2, -20])
output(x1)
output(x2)
output(x3)

#(v)
print("\n(v)")