import numpy as np
import matplotlib.pyplot as plt

# Create x values
x = np.linspace(-10, 10, 1000)

# Functions
linear = x
quadratic = x**2
exponential = np.exp(x / 3)
logarithmic = np.log(x[x > 0])
sigmoid = 1 / (1 + np.exp(-x))
relu = np.maximum(0, x)

# Linear
plt.figure(figsize=(6,4))
plt.plot(x, linear)
plt.title("Linear Function: y = x")
plt.grid(True)
plt.show()

# Quadratic
plt.figure(figsize=(6,4))
plt.plot(x, quadratic)
plt.title("Quadratic Function: y = x²")
plt.grid(True)
plt.show()

# Exponential
plt.figure(figsize=(6,4))
plt.plot(x, exponential)
plt.title("Exponential Function")
plt.grid(True)
plt.show()

# Logarithmic
plt.figure(figsize=(6,4))
plt.plot(x[x > 0], logarithmic)
plt.title("Logarithmic Function: y = log(x)")
plt.grid(True)
plt.show()

# Sigmoid
plt.figure(figsize=(6,4))
plt.plot(x, sigmoid)
plt.title("Sigmoid Function")
plt.grid(True)
plt.show()

# ReLU
plt.figure(figsize=(6,4))
plt.plot(x, relu)
plt.title("ReLU Function")
plt.grid(True)
plt.show()