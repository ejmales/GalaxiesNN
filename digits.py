import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
np.set_printoptions(legacy='1.25')

df = pd.read_csv("optdigits.tra", header=None)
X_train = df.iloc[:, :-1].values #all columns except the last . x training data
y_train = df.iloc[:, -1].values #last column. y training data

np.random.seed(1)

X = X_train /16 #x can go up to 16 so div by 16 to fit sigmoid

y = np.eye(10)[y_train]  #np.eye gives 10x10 identity. indexes at whatever y_train value it is. gives true or false for each digit.


def sigmoid(z):
    return 1 / (1 + np.exp(-z))
lr=0.001 #learning rate
W1 = np.random.uniform(-1, 1, (64,32)); b1 = np.zeros(32)   # hidden layer with 32 hidden neurons
W2 = np.random.uniform(-1, 1, (32, 10)); b2 = np.zeros(10)   # output with 10 output nodes
print(W1.size())
print(W2.size())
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