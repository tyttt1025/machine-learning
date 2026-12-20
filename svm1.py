import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data_banknote_authentication.csv", header=None)
df = df.sample(frac=1, random_state=42)
df.columns = ["variance", "skewness", "curtosis", "entropy", "class"]

x = np.array(df.drop(columns="class"))
y = np.array(df["class"])
y[y == 0] = -1
X_train = np.array(x[:1098])
X_test = np.array(x[1098:])
y_train = np.array(y[:1098])
y_test = np.array(y[1098:])

m = np.array(np.mean(X_train, axis=0))
d = np.array(np.std(X_train, axis=0))
X_train = (X_train - m) / d
X_test = (X_test - m) / d

w = np.zeros((len(np.transpose(X_train))))
b = 0
lr = 0.0000005
c = 0.1

for _ in range(260000):
    l = []
    score = X_train @ w + b
    m = y_train * score
    for i in m:
        if i < 1:
            l.append(1 - i)
        else:
            l.append(0)
    total_loss = 1/2 * np.sum(w ** 2) + c * np.sum(l)
    gw = np.array(w - c * np.transpose(X_train) @ np.array(l))
    gb = -c * np.sum(y_train)

    w = w - (lr * gw)
    b = b - (lr * gb)

print(f"Training loss: {total_loss}")

test_score = X_test @ w + b
test_m = y_test * test_score
for i in test_m:
    if i < 1:
        l.append(1 - i)
    else:
        l.append(0)
total_test_loss = 1/2 * np.sum(w ** 2) + c * np.sum(l)

confusion_matrix = np.zeros((2, 2), dtype=np.int_)
cm_l = []
for i in test_score:
    if i <= 0:
        cm_l.append(0)
    else:
        cm_l.append(1)

y_test[y_test == -1] = 0
for i in range(len(cm_l)):
    confusion_matrix[y_test[i]][cm_l[i]] += 1
accuracy = (confusion_matrix[0][0] + confusion_matrix[1][1]) / len(test_score)

print(f"Testing loss: {total_test_loss}")
print(f"Accuracy score: {accuracy}")
print(f"Confusion matrix: \n {confusion_matrix}")