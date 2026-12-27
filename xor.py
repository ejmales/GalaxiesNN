import numpy as np
import matplotlib.pyplot as plt 
np.random.seed(1)
np.set_printoptions(legacy='1.25')
X = np.array([[0,0,0],[0,0,1],[0,1,0],[0,1,1],
              [1,0,0],[1,1,0],[1,1,1]])
y = np.array([[0,1,1,0,1,0,1]]).T   # XOR answers

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

W1 = np.random.uniform(-1, 1, (3, 8)); b1 = np.zeros(8)   # hidden layer
W2 = np.random.uniform(-1, 1, (8, 1)); b2 = np.zeros(1)   # output

loss=[]
for i in range(10000):
    h = sigmoid(X @ W1 + b1)
    out = sigmoid(h @ W2 + b2)

    d2 = (y - out) * out * (1 - out)
    d1 = (d2 @ W2.T) * h * (1 - h)

    W2 += h.T @ d2;  b2 += d2.sum(0)
    W1 += X.T @ d1;  b1 += d1.sum(0)
    loss.append(((y - out)**2).mean())

x = np.array([[1, 0, 1]])
h = sigmoid(x @ W1 + b1)
print(sigmoid(h @ W2 + b2)) 
print(loss)

plt.plot(loss)
plt.xlabel('iteration')
plt.ylabel('mean squared error')