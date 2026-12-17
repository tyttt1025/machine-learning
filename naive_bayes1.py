import pandas as pd
import numpy as np

df = pd.read_csv("tic-tac-toe.data", header=None)
df = df.sample(frac=1, random_state=42)
columns = ["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "result"]
df.columns = columns 

train_df = df.iloc[:766]
test_df = df.iloc[766:]

def predict(data):
    p = data.groupby("result")
    ca = p["result"].value_counts()
    n_c = ca.loc["negative"]
    p_c = ca.loc["positive"]
    c_p = [n_c / len(data), p_c / len(data)]

    probability = {"negative": {"p1": {}, "p2": {}, "p3": {}, "p4": {}, "p5": {}, "p6": {}, "p7": {}, "p8": {}, "p9": {}}, "positive": {"p1": {}, "p2": {}, "p3": {}, "p4": {}, "p5": {}, "p6": {}, "p7": {}, "p8": {}, "p9": {}}}
    for column in columns[:9]:
        cmi = pd.MultiIndex.from_product([["negative", "positive"], ["x", "o", "b"]])
        c = p[column].value_counts()
        c = c.reindex(cmi, fill_value=0)
        k = len(c.loc["positive"])
        probability["negative"][column] = {"x": (c.loc["negative", "x"] + 1) / (n_c + k), "o": (c.loc["negative", "o"] + 1) / (n_c + k), "b": (c.loc["negative", "b"] + 1) / (n_c + k)}
        probability["positive"][column] = {"x": (c.loc["positive", "x"] + 1) / (p_c + k), "o": (c.loc["positive", "o"] + 1) / (p_c + k), "b": (c.loc["positive", "b"] + 1) / (p_c + k)}

    value = []
    prediction = []
    for index, row in data.iterrows():
        pos = np.array(row.loc[columns[:9]])
        for i, column in enumerate(columns[:9]):
            value.append(probability["negative"][column][pos[i]])
        negative = np.multiply(c_p[0], np.prod(np.array(value)))
        value = []
        for i, column in enumerate(columns[:9]):
            value.append(probability["positive"][column][pos[i]])
        positive = np.multiply(c_p[1], np.prod(np.array(value)))
        value = []
        if positive > negative:
            prediction.append("positive")
        else:
            prediction.append("negative")
    return prediction

train_pred = predict(train_df)
test_pred = predict(test_df)

right = 0
for i in range(len(test_pred)):
    if test_pred[i] == test_df.iloc[i]["result"]:
        right += 1
print(right)

right = 0
for i in range(len(train_pred)):
    if train_pred[i] == train_df.iloc[i]["result"]:
        right += 1
print(right)