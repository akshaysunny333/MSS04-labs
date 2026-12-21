import numpy as np
import matplotlib.pyplot as plt

 
# 5-1) Gradient Descent Function
 
def grad_descent(x_start, f, f_prime, eta=0.1, max_iter=10):
    print()
    print("***** Gradient Descent ******")
    print(f"x_start = {x_start}, eta = {eta}")
    print("j \t | x^(j-1) \t | f_prime(x^(j-1)) \t | x^(j) \t | f(x^(j))")
    print("-" * 85)
    
    # Convert to float (or float numpy array if 2D) to avoid integer type issues
    x = np.array(x_start, dtype=float) if isinstance(x_start, (list, tuple, np.ndarray)) else float(x_start)
    
    for j in range(max_iter):
        grad = f_prime(x)
        x_star = x - eta * grad  # recurrence relation of gradient descent
        print(f"{j+1} \t | {np.round(x, 2)} \t | {np.round(grad, 2)} \t\t | {np.round(x_star, 2)} \t | {np.round(f(x_star), 2)}")
        x = x_star
        
    return x


 
# 5-2a) f(x) = (x - 2)^2 + 1
 
def f_2a(x):
    return (x - 2)**2 + 1

def f_2a_prime(x):
    return 2 * (x - 2)

print("\n--- 5-2a ---")
grad_descent(5.0, f_2a, f_2a_prime, eta=0.1)
grad_descent(5.0, f_2a, f_2a_prime, eta=0.5)
grad_descent(5.0, f_2a, f_2a_prime, eta=1.0)
grad_descent(5.0, f_2a, f_2a_prime, eta=1.1)


 
# 5-2b) f(x) = 0.5 * (x - 2)^2 * x * (x + 2)
 
def f_2b(x):
    return 0.5 * (x - 2)**2 * x * (x + 2)

def f_2b_prime(x):
    return 2 * x**3 - 3 * x**2 - 4 * x + 4

print("\n--- 5-2b ---")
# Starting point = 0
grad_descent(0, f_2b, f_2b_prime, eta=0.1)
grad_descent(0, f_2b, f_2b_prime, eta=0.2)
grad_descent(0, f_2b, f_2b_prime, eta=1.0, max_iter=2)

# Starting point = 3.0
grad_descent(3.0, f_2b, f_2b_prime, eta=0.1)
grad_descent(3.0, f_2b, f_2b_prime, eta=0.2)
grad_descent(3.0, f_2b, f_2b_prime, eta=1.0, max_iter=2)


 
# 5-2c) f(x1, x2) = (x1 - 2)^2 + (x2 - 2)^2 + 1
 
def f_2c(x):  # x = np.array([x1, x2])
    return (x[0] - 2)**2 + (x[1] - 2)**2 + 1

def f_2c_prime(x):
    return np.array([2 * (x[0] - 2), 2 * (x[1] - 2)])

print("\n--- 5-2c ---")
grad_descent(np.array([3, 2]), f_2c, f_2c_prime, eta=0.1, max_iter=20)
grad_descent(np.array([4, 3]), f_2c, f_2c_prime, eta=0.1, max_iter=20)


 
# 5-2d) f(x1, x2) = 0.5*(x1-2)^2*x1*(x1+2) + 0.5*(x2-2)^2*x2*(x2+2)
 
def f_2d(x):  # x = np.array([x1, x2])
    return f_2b(x[0]) + f_2b(x[1])

def f_2d_prime(x):
    return np.array([f_2b_prime(x[0]), f_2b_prime(x[1])])

print("\n--- 5-2d ---")
grad_descent(np.array([3, 3]), f_2d, f_2d_prime, eta=0.1, max_iter=20)
grad_descent(np.array([-1, -1]), f_2d, f_2d_prime, eta=0.1, max_iter=20)
grad_descent(np.array([-1, 3]), f_2d, f_2d_prime, eta=0.1, max_iter=20)


 
# 5-3) Plots of 2a, 2b (1D) and 2c, 2d (2D Contour Plots)
 
plt.figure(figsize=(12, 10))

# --- Plot 2a: -1 <= x <= 5 ---
plt.subplot(221)
x_2a = np.linspace(-1, 5, 200)
plt.plot(x_2a, f_2a(x_2a), 'b-')
plt.title("2a) $f(x) = (x-2)^2 + 1$")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid()

# --- Plot 2b: -3 <= x <= 3 ---
plt.subplot(222)
x_2b = np.linspace(-3, 3, 200)
plt.plot(x_2b, f_2b(x_2b), 'r-')
plt.title("2b) $f(x) = 0.5(x-2)^2 x(x+2)$")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid()

# --- Contour Plot 2c: -1 <= x1 <= 5, -1 <= x2 <= 5 ---
plt.subplot(223)
x1_c = np.linspace(-1, 5, 100)
x2_c = np.linspace(-1, 5, 100)
XX1_c, XX2_c = np.meshgrid(x1_c, x2_c)
Z_c = (XX1_c - 2)**2 + (XX2_c - 2)**2 + 1

plt.contourf(XX1_c, XX2_c, Z_c, 30, cmap="viridis")
plt.colorbar()
plt.title("2c) Contour Plot of $f(x_1, x_2)$")
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.grid()

# --- Contour Plot 2d: -3 <= x1 <= 3, -3 <= x2 <= 3 ---
plt.subplot(224)
x1_d = np.linspace(-3, 3, 100)
x2_d = np.linspace(-3, 3, 100)
XX1_d, XX2_d = np.meshgrid(x1_d, x2_d)
Z_d = f_2b(XX1_d) + f_2b(XX2_d)

plt.contourf(XX1_d, XX2_d, Z_d, 30, cmap="viridis")
plt.colorbar()
plt.title("2d) Contour Plot of $f(x_1, x_2)$")
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.grid()

plt.suptitle("Exercise 5: Gradient Descent Functions")
plt.show()