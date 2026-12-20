import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("reaction_data.csv")
x = np.transpose(np.array([df["T"], df["Vdot"], df["CA_in"], df["CB_in"], df["CY_in"], df["CZ_in"]]))
y = np.array(df["CY_out"])
train_x = np.array(x[:1638])
train_y = np.array(y[:1638])
test_x = np.array(x[1638:])
test_y = np.array(y[1638:])
figure, axes = plt.subplots(3, 2)
axes[0, 0].scatter(df["T"], y)
axes[0, 0].set_title("Temperature")
axes[1, 0].scatter(df["Vdot"], y)
axes[1, 0].set_title("Volumetric flow rate")
axes[2, 0].scatter(df["CA_in"], y)
axes[2, 0].set_title("A input")
axes[0, 1].scatter(df["CB_in"], y)
axes[0, 1].set_title("B input")
axes[1, 1].scatter(df["CY_in"], y)
axes[1, 1].set_title("Y input")
axes[2, 1].scatter(df["CZ_in"], y)
axes[2, 1].set_title("Z input")
plt.tight_layout()
plt.show()

w = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
b = 0
h = 0.1
lr = 0.0004

m = np.array(np.mean(train_x, axis=0))
d = np.array(np.std(train_x, axis=0))
train_x = (train_x - m) / d
test_x = (test_x - m) / d

for i in range(200000):
    pred_trainy = (train_x @ w) + b
    e = np.sum(np.square(train_y - pred_trainy)) / len(pred_trainy)

    gw = np.array(-2 * (np.transpose(train_x) @ (train_y - pred_trainy)) / len(pred_trainy))
    gb = -2 * np.mean(train_y - pred_trainy)

    for j in range(6):
        w[j] = w[j] - (lr * gw[j])
    b = b - (lr * gb)

plt.scatter(train_y, pred_trainy, label="Training Predictions")
plt.xlabel("Actual Value")
plt.xlim(0, 8)
plt.ylabel("Predicted Value")
plt.ylim(0, 8)
plt.plot([0, 8], [0, 8], color="red", label="Perfect Prediction Line")
plt.legend()
plt.show()

pred_testy = (test_x @ w) + b
test_e = np.sum(np.square(test_y - pred_testy)) / len(pred_testy)

plt.scatter(test_y, pred_testy, label="Testing Predictions")
plt.xlabel("Actual Value")
plt.xlim(0, 8)
plt.ylabel("Predicted Value")
plt.ylim(0, 8)
plt.plot([0, 8], [0, 8], color="red", label="Perfect Prediction Line")
plt.legend()
plt.show()


