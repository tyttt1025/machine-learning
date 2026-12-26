import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

df = pd.read_csv("agaricus-lepiota.data", header=None)
columns = ["p", "cap-shape", "cap-surface", "cap-color", "bruises", "odor", "gill-attachment", "gill-spacing", "gill-size","gill-color", "stalk-shape", "stalk-root", "stalk-surface-above-ring", "stalk-surface-below-ring", "stalk-color-above-ring","stalk-color-below-ring", "veil-type", "veil-color", "ring-number", "ring-type", "spore-print-color", "population", "habitat"]
df.columns = columns
df = df.sample(frac=1, random_state=42)
x = df[df.drop(columns=["p"]).columns]
df["p"] = df["p"].map({"e": 0, "p": 1})
y = df["p"]
lr = 0.1

train_X = x.iloc[:6499]
train_y = y.iloc[:6499]
test_X = x.iloc[6499:]
test_y = y.iloc[6499:]

ep_propotion = train_y.value_counts()[1] / len(train_y)
raw_score = np.log(ep_propotion / (1 - ep_propotion))
propotions = np.full(len(train_y), raw_score)
probability = 1 / (1 + np.e ** -propotions)
residuals = train_y - probability
train_X["residuals"] = residuals
features = list(train_X.drop(columns=["residuals"]).columns)

def sse(r):
    m = np.mean(r)
    d = (r - m) ** 2
    return np.sum(d)

def best_split(data, features):
    best_feature = None
    best_sse = float("inf")
    for i in features:
        feature_sse = 0
        for value, group in data.groupby(i):
            feature_sse += sse(group["residuals"])
        if feature_sse < best_sse:
            best_sse = feature_sse
            best_feature = i
    return best_feature, best_sse

def build_tree(data, features, depth=0, max_depth=3, min_samples_split=5):
    if depth >= max_depth:
        return np.mean(data["residuals"])
    if len(data) < min_samples_split:
        return np.mean(data["residuals"])
    if len(features) == 0:
        return np.mean(data["residuals"])
    best_feature, best_sse = best_split(data, features)
    if sse(data["residuals"]) <= best_sse:
        return np.mean(data["residuals"])
    remain_features =  [i for i in features if i != best_feature]
    branches = {}
    for value, group in data.groupby(best_feature):
        branches[value] = build_tree(group, remain_features, depth + 1, max_depth, min_samples_split)
    return {"feature": best_feature, "branches": branches}

def predict(tree, row):
    feature = tree["feature"]
    value = row[feature]
    branch = tree["branches"][value]
    if isinstance(branch, dict):
        return predict(branch, row)
    else:
        return branch

ep_propotion = test_y.value_counts()[1] / len(test_y)
raw_score = np.log(ep_propotion / (1 - ep_propotion))
propotions = np.full(len(test_y), raw_score)
probability = 1 / (1 + np.e ** -propotions)
residuals = test_y - probability
test_X["residuals"] = residuals
features = list(test_X.drop(columns=["residuals"]).columns)

log_loss = []
trees = []
for i in range(20):
    final_predictions = []
    tree = build_tree(train_X, features)
    trees.append(tree)
    for j in range(len(test_X)):
        tree_prediction = predict(tree, test_X.iloc[j])
        final_predictions.append(lr * tree_prediction)
    propotions = propotions + np.array(final_predictions)
    probability = 1 / (1 + np.e ** -propotions)
    residuals = test_y - probability
    test_X["residuals"] = residuals
    features = list(test_X.drop(columns=["residuals"]).columns)
    log_loss.append(np.mean(-((test_y * np.log(probability)) + ((1 - test_y) * np.log(1 - probability)))))

predictions = np.where(probability >= 0.5, 1, 0)
right = 0
for i in range(len(predictions)):
    if predictions[i] == test_y.iloc[i]:
        right += 1
print(right / len(predictions))
print(confusion_matrix(test_y, predictions))