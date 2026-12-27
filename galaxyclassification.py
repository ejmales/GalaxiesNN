import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.io import fits
from astroquery.skyview import SkyView
import astropy.units as u
from astropy.utils.data import conf
conf.remote_timeout = 60
from galaxies import galaxies
from pathlib import Path
from astropy.coordinates import SkyCoord
import time

for label, objects in galaxies.items():
    folder = Path("galaxy_data") / label
    folder.mkdir(parents=True, exist_ok=True)
    
    for name, coords in objects.items():
        path = folder / f"{name}.fits"
        if path.exists():
            continue                   
        for survey in ["DSS2 Red", "DSS1 Red", "DSS"]:
            try:
                position = SkyCoord(coords, frame="icrs")
                images = SkyView.get_images(position=position, survey=[survey],
                                radius=5 * u.arcmin, pixels=100)
                if images:
                    images[0].writeto(path)
                    print("saved", path, "from", survey)
                    break
                else:
                    print("no image for", name)
            except Exception as e:
                print("failed", name, e)

        time.sleep(1) 
from pathlib import Path
from astropy.io import fits
import pandas as pd
import numpy as np

rows = []
for path in sorted(Path("galaxy_data").glob("*/*.fits")):
    with fits.open(path, memmap=False) as hdul:
        data = hdul[0].data.astype(np.float32)

    rows.append({"name": path.stem,
                 "label": path.parent.name,
                 "path": str(path),
                 "image": data})

df = pd.DataFrame(rows)
df = df.sample(frac=1,random_state=1).reset_index(drop=True)
x_train= df.iloc[0:150, 3]
x_train = np.stack(x_train.to_numpy()).astype(np.float32)
xmax=np.max(x_train)
x=x_train/xmax
x = x.reshape(len(x), -1)

y_train=df.iloc[0:150,1]
labels = {"elliptical": 0, "irregular": 1, "lenticular": 2, "spiral": 3}
y = np.eye(4)[(y_train.map(labels).to_numpy())]
x_test=df.iloc[150:198, 3]
x_test=(np.stack(x_test.to_numpy()).astype(np.float32))
x_t = x_test.reshape(len(x_test), -1) / xmax

y_test=df.iloc[150:198,1]
np.random.seed(1)
test_nums = y_test.map(labels).to_numpy()
def sigmoid(z):
    return 1 / (1 + np.exp(-z)) #elementwise

lr=0.001 #learning rate

W1 = np.random.uniform(-1, 1, ((100**2),32)); b1 = np.zeros(32)   # hidden layer with 32 hidden neurons. random weights 64x32
W2 = np.random.uniform(-1, 1, (32, 4)); b2 = np.zeros(4)   # output with 10 output nodes. random weights 32x10

for i in range(10000):
    h = sigmoid(x @ W1 + b1) #sig(XW1 +b1) hidden layer 30x1600 @ 1600x32
    out = sigmoid(h @ W2 + b2) #sig(hW2 +b2) output 30x32@32x4
#backpropagation
    #d1 and d2 are -∂L/∂z: which way, and how strongly, one neuron's weighted sum z should move for one image to reduce the loss.
    d2 = (y - out) * out * (1 - out) #∂L/∂out=-(y-out), ∂out/∂z=out(1-out), so ∂L/∂z=-(y-out)(1-out)out
    d1 = (d2 @ W2.T) * h * (1 - h) #Hidden neurons have no target, so y - out is replaced by d2@W2.T: the output errors passed back through the weights

    W2 += lr* h.T @ d2;  b2 += lr* d2.sum(0) #updated weights. multiply by whatever fed into the neuron: 
    W1 += lr* x.T @ d1;  b1 += lr* d1.sum(0) #h.T @ d2 for W2 and X.T @ d1 for W1.
h_test = sigmoid(x_t @ W1 + b1)
out_test = sigmoid(h_test @ W2 + b2)

guesses = out_test.argmax(1)
print("guessed:", guesses)
print("actual: ", test_nums)
print((guesses == test_nums).mean())
names = {num: name for name, num in labels.items()}
for i in range(0,len(x_test)):
    x_test[i].reshape(100,100)
    if guesses[i]!=test_nums[i]:
        plt.imshow(x_test[i],cmap='gray')
        plt.title(f'guessed {names[guesses[i]]}, actual {names[test_nums[i]]}')
        plt.show()