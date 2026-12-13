import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("penguin_data.csv")
data = df.dropna(subset=["species", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"])
rng = np.random.default_rng(seed=1)
x = np.transpose((np.array([data["bill_length_mm"], data["bill_depth_mm"], data["flipper_length_mm"], data["body_mass_g"]])))
y = np.array(data["species"])
index = np.arange(0, len(x))
rng.shuffle(index)
x = x[index]
y = y[index]

X_train = np.array(x[:275])
X_test = np.array(x[275:])
y_train = np.array(y[:275])
y_test = np.array(y[275:])

m = np.array(np.mean(X_train, axis=0))
d = np.array(np.std(X_train, axis=0))
X_train = (X_train - m) / d
X_test = (X_test - m) / d

def k_nearest_neighbors(x_data, y_data):
    predictions = []
    for penguin in x_data:
        d = np.array(np.sqrt(np.sum(((penguin - x_data) ** 2), axis=1)))
        d_s = np.argsort(d)
        knn = d_s[1:6]
        species_v = np.array(y_data[knn])
        count = np.unique(species_v, return_counts=True)
        v = np.argmax(count[1])
        predictions.append(species_v[v])

    confusion = np.zeros((3, 3), dtype=np.int_)
    species_i = {
        "Adelie": 0,
        "Gentoo" : 1,
        "Chinstrap": 2
    }
    wrong = 0
    for i, prediction in enumerate(predictions):
        if prediction != y_data[i]:
            wrong += 1
        confusion[species_i[prediction]][species_i[y_data[i]]] += 1
    correct = len(y_data) - wrong
    accuracy = correct / len(y_data)

    return [accuracy, confusion]

print(k_nearest_neighbors(X_train, y_train)[0])
print(k_nearest_neighbors(X_train, y_train)[1])
print(k_nearest_neighbors(X_test, y_test)[0])
print(k_nearest_neighbors(X_test, y_test)[1])