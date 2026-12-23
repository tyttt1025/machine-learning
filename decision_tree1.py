import pandas as pd
import numpy as np

df = pd.read_csv("agaricus-lepiota.data", header=None)
columns = ["p", "cap-shape", "cap-surface", "cap-color", "bruises", "odor", "gill-attachment", "gill-spacing", "gill-size","gill-color", "stalk-shape", "stalk-root", "stalk-surface-above-ring", "stalk-surface-below-ring", "stalk-color-above-ring","stalk-color-below-ring", "veil-type", "veil-color", "ring-number", "ring-type", "spore-print-color", "population", "habitat"]
df.columns = columns
df = df.sample(frac=1, random_state=42)
x = df.drop(columns=["p"]).columns
y = np.array(df["p"])

train_df = df.iloc[:6498]
test_df = df.iloc[6498:]

def gini_impurity(g):
    count = g.value_counts().reindex(["e", "p"], fill_value=0)
    e = int(count["e"]) / len(g)
    p = int(count["p"]) / len(g)
    g_i = 1 - ((e ** 2) + (p ** 2)) 
    return g_i

def split(data, c):
    impurity = []
    p = []
    w = 0
    for value, group in data.groupby(c):
        impurity.append(gini_impurity(group["p"]))
        p.append(len(group) / len(data))
    w += np.sum(np.array(impurity) * np.array(p))
    return w

def best_feature(data, features):
    #features = data.drop(columns=["p"]).columns
    impurities = {}
    for i in features:
        data.groupby(i)
        impurities[i] = split(data, i)
    return min(impurities, key=impurities.get)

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
    feature = best_feature(data, features)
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

def predict(tree, row):
    feature = tree["feature"]
    value = row[feature]
    if value in tree["branches"].keys():
        branch = tree["branches"][value]
    else:
        return tree["majority"]
    if isinstance(branch, dict):
        return predict(branch, row)
    else:
        return branch

if __name__ == "__main__":
    right = 0
    class_index = {
        "e": 0,
        "p": 1
    }
    confusion_matrix = np.zeros((2, 2), dtype=np.int_)
    tree = build_tree(train_df, x)
    for d in range(len(test_df)):
        prediction = predict(tree, test_df.iloc[d])
        actual = test_df["p"].iloc[d]
        if prediction == actual:
            right += 1
        confusion_matrix[class_index[prediction]][class_index[actual]] += 1
    print(right / len(test_df))
    print(tree)
    print(confusion_matrix)