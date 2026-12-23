import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from decision_tree1 import (gini_impurity, split, best_feature, predict)

df = pd.read_csv("agaricus-lepiota.data", header=None)
columns = ["p", "cap-shape", "cap-surface", "cap-color", "bruises", "odor", "gill-attachment", "gill-spacing", "gill-size","gill-color", "stalk-shape", "stalk-root", "stalk-surface-above-ring", "stalk-surface-below-ring", "stalk-color-above-ring","stalk-color-below-ring", "veil-type", "veil-color", "ring-number", "ring-type", "spore-print-color", "population", "habitat"]
df.columns = columns
df = df.sample(frac=1, random_state=42)
x = df.drop(columns=["p"])
y = np.array(df["p"])

train_df = df.iloc[:6499]
test_df = df.iloc[6499:]

def generate_bootstrap(data):
    ds = data.sample(frac=1, replace=True)
    return ds

def feature_selection(data):
    features = np.array(data)
    m = np.floor(np.sqrt(len(features)))
    rng = np.random.default_rng()
    selected = rng.choice(features, size=int(m), replace=False)
    return selected

def build_tree(data, features):
    if len(features) == 0:
        count = data["p"].value_counts().reindex(["e", "p"], fill_value=0)
        e = int(count["e"])
        p = int(count["p"])
        if e > p:
            return e
        elif e < p:
            return p
        else:
            return e
    count = data["p"].value_counts().reindex(["e", "p"], fill_value=0)
    e = int(count["e"])
    p = int(count["p"])
    if p == 0:
        return "e"
    if e == 0:
        return "p"
    subset = feature_selection(features)
    feature = best_feature(data, subset)
    remain_features = [i for i in features if i != feature]
    groups = {"feature": feature, "majority": "", "branches": {}}
    count = data["p"].value_counts().reindex(["e", "p"], fill_value=0)
    e = int(count["e"])
    p = int(count["p"])
    if p == 0 and e == 0:
        groups["majority"] = "p"
    elif p == 0:
        groups["majority"] = "e"
    elif e == 0:
        groups["majority"] = "p"
    elif e > p:
        groups["majority"] = "e"
    elif e < p:
        groups["majority"] = "p"
    for value, group in data.groupby(feature):
        count = group["p"].value_counts().reindex(["e", "p"], fill_value=0)
        e = int(count["e"])
        p = int(count["p"])
        if p == 0:
            groups["branches"][value] = "e"
        elif e == 0:
            groups["branches"][value] = "p"
        elif e != 0 and p != 0 and e > p:
            groups["branches"][value] = build_tree(group, remain_features)
        elif e != 0 and p != 0 and e < p:
            groups["branches"][value] = build_tree(group, remain_features)
    return groups

def build_forest(data, n):
    forest = []
    for i in range(n):
        sample = generate_bootstrap(data)
        features = data.drop(columns=["p"]).columns
        forest.append(build_tree(sample, np.array(features)))
    return forest

def predict_forest(data, forest):
    predictions = []
    for d in range(len(data)):
        forest_predictions = []
        for tree in forest:
            forest_predictions.append(predict(tree, data.iloc[d]))
        predictions.append(pd.Series(forest_predictions).value_counts().idxmax())
    return predictions

forest = build_forest(train_df, 50)
predictions = predict_forest(test_df, forest)
right = 0
for i in range(len(predictions)):
    actual = test_df["p"].iloc[i]
    if predictions[i] == actual:
        right += 1
print(confusion_matrix(test_df["p"], predictions))
print(right / len(predictions))