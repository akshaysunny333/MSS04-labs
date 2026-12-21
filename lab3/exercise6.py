import numpy as np
import matplotlib.pyplot as plt

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
##define Dence layer class
class Dense_layer():
    def __init__(self,n_inputs,n_neurons):
        self.n_inputs=n_inputs
        self.n_neurons=n_neurons
        self.weights=np.random.randn(n_neurons,n_inputs)
        self.biases=np.random.randn(n_neurons)
    def activation(self,x):
        return sigmoid(np.dot(self.weights,x) + self.biases)


## define neural network classes
class my_nn():
    def __init__(self,lay_sizes):
        self.n_layers=len(lay_sizes)
        self.lay_list=[Dense_layer(lay_sizes[i],lay_sizes[i+1])\
                        for i in range(self.n_layers-1)]
    def output(self,x): # computes the output y_hat on x=(vector of) inputs of nn
        a=x
        for lay in self.lay_list:
            a=lay.activations(a)
        return(a)
    def C_prime(self,y_hat,y): # returns dCdy_hat where C is tthe individual loss function
        return(y_hat - y)
    def learn(self,training_data):
        s=len(training_data)


nn1 = my_nn([2,2,1])
layer1 = nn1.lay_list[0] 
print(f"layer1.weights = {layer1.weights}, layer1.biases = {layer1.biases}")
layer2 = nn1.lay_list[1]
print(f"layer2.weights = {layer2.weights}, layer2.biases = {layer2.biases}")