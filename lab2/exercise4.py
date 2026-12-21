import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

#(i)
print("\n(i)")
#define weights matrix
w = np.array([-0.8, 0.5, 1])    
#define bias               
b = 2
x = np.array([1, -2, -1])
#compute logit z
z = np.dot(w,x)+b
#Compute activation
y =sigmoid(z)
print (f"X= {x}, \n y = {y}")
x = np.array([-0.8, 6.4, 3.4])
z = np.dot(w,x)+b
y = sigmoid(z)
print (f"X= {x}, \n y = {y}")

#(ii)
print("\n(ii)")
def output(x):
    #weight and bias layer 1
    w1=np.array([[0.8, -1, -0.4], [0.2,-2,-0.5]])
    b1=np.array([2,1])
    #weight and bias layer 2
    w2=np.array([2,3])
    b2=-1
    #compute logit z1 and activation
    z1 = np.dot(w1,x)+b1
    a1 = sigmoid(z1)
    #compute logit z2 and activation
    z2 = np.dot(w2,a1)+b2
    a2 = sigmoid(z2)
    return(a2)


x= np.array([0.4, -2.8, 1.2])
y = output(x)
print (f"X= {x}, \n y = {y}")
x= np.array([-0.02, 0.05, -0.08])
y = output(x)
print (f"X= {x}, \n y = {y}")

#(iii)
print("\n(iii)")
def output(x):
    w1 = np.array([[1, -1], [-1, 1]])
    b1 = np.array([-1.2, -1.2])
    w2 = np.array([1, 1])
    b2 = -0.5
    z1= np.dot(w1,x)+b1
    a1 = sigmoid(z1)
    z2 = np.dot(w2,a1)+b2
    a2 = sigmoid(z2)
    return(a2)

x1 = np.array([1,1])
x2 = np.array([1,0])
x3 = np.array([0,1])
x4 = np.array([0,0])
y1 = output(x1)
y2 = output(x2)
y3 = output(x3)
y4 = output(x4)
print (f"X= {x1}, \n y = {y1}")
print (f"X= {x2}, \n y = {y2}")
print (f"X= {x3}, \n y = {y3}") 
print (f"X= {x4}, \n y = {y4}")

#(iv)
print("\n(iv)")
def output(x):
    w1 = np.array([[0.1, 0.4], [-0.2, -0.5], [0.8, -1.2]])
    b1 = np.array([-2, 1.5, -1])
    w2 = np.array([-0.5, 0.8, -0.4])
    b2 = 3
    z1= np.dot(w1,x)+b1
    a1 = sigmoid(z1)
    z2 = np.dot(w2,a1)+b2
    a2 = sigmoid(z2)
    return(a2)

x1 = np.array([-3, 2])
x2 = np.array([1.22, -0.84])
x3 = np.array([18.2, -20])
y1 = output(x1)
y2 = output(x2)
y3 = output(x3)
print (f"X= {x1}, \n y = {y1}")
print (f"X= {x2}, \n y = {y2}")
print (f"X= {x3}, \n y = {y3}") 

#(v)
print("\n(v)")
def output(x):
    w1 = np.array([[0.8, 0.1, -0.6], [-0.5, -0.4, 1.2]])
    b1 = np.array([-2, 4])
    w2 = np.array([[-1.2, 0.6], [1.4, 0.1], [-0.2, 0.5], [2, -1.5]])
    b2 = np.array([-2.5, 1.5, -0.8, 1.6])
    w3 = np.array([[1.6, -1, -1.2, -0.4], [0.1, -0.4, 0.8, -1.4]])
    b3 = np.array([-1.4, 2.2])
    w4 = np.array([[0.5, -1.2], [0.8, -1], [-0.6, -0.2]])
    b4 = np.array([-1, -2, -3])
    z1 = np.dot(w1,x)+b1
    a1 = sigmoid(z1)
    z2 = np.dot(w2,a1)+b2
    a2 = sigmoid(z2)
    z3 = np.dot(w3,a2)+b3
    a3 = sigmoid(z3)
    z4 = np.dot(w4,a3)+b4
    a4 = sigmoid(z4)
    return(a4)

x1 = np.array([-1, 0, 1])
x2 = np.array([0.5, -2.4, 1.2])
x3 = np.array([0.04, -0.1, 0.06]) 
y1 = output(x1)
y2 = output(x2)
y3 = output(x3)
print (f"X= {x1}, \n y = {y1}")
print (f"X= {x2}, \n y = {y2}")
print (f"X= {x3}, \n y = {y3}") 


