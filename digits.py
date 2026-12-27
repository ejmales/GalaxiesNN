import pandas as pd

df = pd.read_csv("optdigits.tra", header=None)
X_train = df.iloc[:, :-1].values  
y_train = df.iloc[:, -1].values   

import numpy as np
import matplotlib.pyplot as plt 
np.set_printoptions(legacy='1.25')
np.random.seed(1)

X = X_train /16

y = np.eye(10)[y_train]  


def sigmoid(z):
    return 1 / (1 + np.exp(-z))
lr=0.001
W1 = np.random.uniform(-1, 1, (64,32)); b1 = np.zeros(32)   # hidden layer
W2 = np.random.uniform(-1, 1, (32, 10)); b2 = np.zeros(10)   # output

loss=[]
for i in range(1000):
    h = sigmoid(X @ W1 + b1)
    out = sigmoid(h @ W2 + b2)

    d2 = (y - out) * out * (1 - out)
    d1 = (d2 @ W2.T) * h * (1 - h)

    W2 += lr* h.T @ d2;  b2 += lr* d2.sum(0)
    W1 += lr* X.T @ d1;  b1 += lr* d1.sum(0)
    loss.append(((y - out)**2).mean())

df2 = pd.read_csv("optdigits.tes", header=None)
X_test = df2.iloc[:, :-1].values  
y_test = df2.iloc[:, -1].values   

h = sigmoid(X_test/16 @ W1 + b1)
out = sigmoid(h @ W2 + b2)
print((out.argmax(1) == y_test).mean())

guesses = out.argmax(1)
print ('actual',y_test[:10])
print('guess',guesses[:10])
wrong = np.where(guesses != y_test)[0]

for i in wrong[:1]:
    plt.figure()
    plt.imshow(X_test[i].reshape(8,8), cmap="gray")
    plt.title(f"guessed {guesses[i]}, actually {y_test[i]}")
    plt.show()

plt.plot(loss)
plt.xlabel('iteration')
plt.ylabel('mean squared error')