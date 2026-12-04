import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = {"house size": [50, 70, 90, 110, 130, 150], "price": [100000, 140000, 180000, 220000, 260000, 300000]}
df = pd.DataFrame(data)
plt.scatter(data["house size"], data["price"])
plt.xlabel("House size")
plt.ylabel("Price")
plt.tight_layout()
plt.show()

w = 0 
b = 0
h = 0.1
lr = 0.00008
x = np.array(data["house size"])
y = np.array(data["price"]) 


for _ in range(320000):
    pred_y = w*x + b
    e = np.sum(np.square(y - pred_y)) / len(pred_y)

    w += h
    pred_y = w*x + b
    nw_e = np.sum(np.square(y - pred_y)) / len(pred_y)
    w -= h

    b += h
    pred_y = w*x + b
    nb_e = np.sum(np.square(y - pred_y)) / len(pred_y)
    b -= h 

    gw = -2 * np.mean(x * (y - pred_y))
    gb = -2 * np.mean(y - pred_y)
    w = w - (lr * gw)
    b = b - (lr * gb)

pred_y = w*x + b

plt.scatter(data["house size"], data["price"])
plt.xlabel("House size")
plt.ylabel("Price")
plt.plot(x, pred_y)
plt.tight_layout()
plt.show()

size = int(input("House size: "))
print(round(size*w + b, 2))
