import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
np.set_printoptions(legacy='1.25')

df = pd.read_csv("optdigits.tra", header=None)
X_train = df.iloc[:, :-1].values #all columns except the last . x training data
y_train = df.iloc[:, -1].values #last column. y training data

np.random.seed(1)

X = X_train /16 #x can go up to 16 so div by 16 to fit sigmoid
print(X.shape)
y = np.eye(10)[y_train]  #np.eye gives 10x10 identity. indexes at whatever y_train value it is. gives true or false for each digit.
print(y.shape)

def sigmoid(z):
    return 1 / (1 + np.exp(-z)) #elementwise
lr=0.001 #learning rate
W1 = np.random.uniform(-1, 1, (64,32)); b1 = np.zeros(32)   # hidden layer with 32 hidden neurons. random weights 64x32
W2 = np.random.uniform(-1, 1, (32, 10)); b2 = np.zeros(10)   # output with 10 output nodes. random weights 32x10

loss=[]
for i in range(1000):
    h = sigmoid(X @ W1 + b1) #sig(XW1 +b1) hidden layer 3823x32
    out = sigmoid(h @ W2 + b2) #sig(hW2 +b2) output 3823x10
#backpropagation
    #d1 and d2 are -∂L/∂z: which way, and how strongly, one neuron's weighted sum z should move for one image to reduce the loss.
    d2 = (y - out) * out * (1 - out) #∂L/∂out=-(y-out), ∂out/∂z=out(1-out), so ∂L/∂z=-(y-out)(1-out)out
    d1 = (d2 @ W2.T) * h * (1 - h) #Hidden neurons have no target, so y - out is replaced by d2@W2.T: the output errors passed back through the weights

    W2 += lr* h.T @ d2;  b2 += lr* d2.sum(0) #updated weights. multiply by whatever fed into the neuron: 
    W1 += lr* X.T @ d1;  b1 += lr* d1.sum(0) #h.T @ d2 for W2 and X.T @ d1 for W1.
    loss.append(((y - out)**2).mean())

df2 = pd.read_csv("optdigits.tes", header=None) #testing data
X_test = df2.iloc[:, :-1].values  
y_test = df2.iloc[:, -1].values   

h = sigmoid(X_test/16 @ W1 + b1)
out = sigmoid(h @ W2 + b2)
print((out.argmax(1) == y_test).mean()) #gives the position of the largest value in each row of out. Each row is one image's 10 scores, so that position is the network's guessed digit.

guesses = out.argmax(1) #The 1 is the axis: search across the columns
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