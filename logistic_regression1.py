import pandas as pd
import numpy as np

df = pd.read_csv("processed.cleveland.data", header=None, na_values="?")
columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
df = df.dropna()
df.columns = columns
df.loc[df["target"] > 1, "target"] = 1

x = np.array(df.drop(columns=["target"]))
y = np.array(df["target"])
rng = np.random.default_rng(seed=1)
index = np.arange(0, len(x))
x = x[index]
y = y[index]

X_train = np.array(x[:178])
y_train = np.array(y[:178])
X_test = np.array(x[178:])
y_test = np.array(y[178:])

m = np.array(np.mean(X_train, axis=0))
d = np.array(np.std(X_train, axis=0))
X_train = (X_train - m) / d
X_test = (X_test - m) / d

w = np.zeros(13, dtype=np.float32)
b = 0
lr = 0.0001

for i in range(550000):
    lin_pred = np.array((X_train @ w) + b)
    sig_pred = np.array(1 / (1 + np.e ** -(lin_pred)))
    l = -((y_train * np.log(sig_pred)) + ((1 - y_train) * np.log(1 - sig_pred)))

    gw = np.array(np.transpose(X_train) @ (sig_pred - y_train) / len(sig_pred))
    gb = np.sum(sig_pred - y_train) / len(sig_pred)

    for j in range(len(w)):
        w[j] = w[j] - (lr * gw[j])
        b = b - (lr * gb)

for i in range(len(sig_pred)):
    if sig_pred[i] < 0.5:
        sig_pred[i] = 0
    elif sig_pred[i] > 0.5:
        sig_pred[i] = 1

right = 0
for i in range(len(sig_pred)):
    if sig_pred[i] == y_train[i]:
        right += 1
print(right / len(sig_pred))

print(w, b)
testlin_pred = np.array((X_test @ w) + b)
testsig_pred = np.array(1 / (1 + np.e ** -(testlin_pred)))
test_l = -((y_test * np.log(testsig_pred)) + ((1 - y_test) * np.log(1 - testsig_pred)))

test = testsig_pred.copy()
for i in range(len(testsig_pred)):
    if testsig_pred[i] < 0.5:
        testsig_pred[i] = 0
    elif testsig_pred[i] > 0.5:
        testsig_pred[i] = 1

right = 0
for i in range(len(testsig_pred)):
    if testsig_pred[i] == y_test[i]:
        right += 1
    else:
        print(test[i], testsig_pred[i])
print(right / len(testsig_pred))

confusion_matrix = np.zeros((2, 2), dtype=np.int_)
for i in range(len(testsig_pred)):
    confusion_matrix[int(y_test[i])][int(testsig_pred[i])] += 1
print(confusion_matrix)