import gzip
import struct
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

with gzip.open("MNIST/train-images-idx3-ubyte.gz", "rb") as f:
    train_images = f.read()
with gzip.open("MNIST/train-labels-idx1-ubyte.gz", "rb") as f:
    training_labels = f.read()
with gzip.open("MNIST/t10k-images-idx3-ubyte.gz", "rb") as f:
    test_images = f.read()
with gzip.open("MNIST/t10k-labels-idx1-ubyte.gz", "rb") as f:
    testing_labels = f.read()

train_numbers = struct.unpack(">I", train_images[4:8])[0]
train_rows = struct.unpack(">I", train_images[8:12])[0]
train_columns = struct.unpack(">I", train_images[12:16])[0]
train_labels = struct.unpack(">I", training_labels[4:8])[0]

test_numbers = struct.unpack(">I", test_images[4:8])[0]
test_rows = struct.unpack(">I", test_images[8:12])[0]
test_columns = struct.unpack(">I", test_images[12:16])[0]
test_labels = struct.unpack(">I", testing_labels[4:8])[0]

train_pixel_data = train_images[16:]
train_images_array = np.frombuffer(train_pixel_data, dtype=np.uint8)
train_images_array = train_images_array.reshape(60000, 28, 28)
train_labels_array = np.frombuffer(training_labels[8:], dtype=np.uint8)

test_pixel_data = test_images[16:]
test_images_array = np.frombuffer(test_pixel_data, dtype=np.uint8)
test_images_array = test_images_array.reshape(10000, 28, 28)
test_labels_array = np.frombuffer(testing_labels[8:], dtype=np.uint8)

plt.imshow(train_images_array[0], cmap="grey")
plt.show()

train_images_array = train_images_array.reshape(60000, 784)
train_images_array = train_images_array / 255

rng = np.random.default_rng(seed=1)
W1 = rng.uniform(-0.1, 0.1, (784, 128))
b1 = np.zeros(128)
lr = 0.01

W2 = rng.uniform(-0.1, 0.1, (128, 10))
b2 = np.zeros(10)

losses = []

for epoch in range(4):
    for i in range(len(train_images_array)):
        inputs = train_images_array[i]
        label = train_labels_array[i]
        z1 = inputs @ W1 + b1
        output = np.maximum(0, z1)
        z2 = output @ W2 + b2

        exp_scores = np.exp(z2)
        total = np.sum(exp_scores)
        probabilities = exp_scores / total
        l = -(np.log(probabilities[label]))
        losses.append(l)

        y = np.zeros(10)
        y[label] = 1
        dz2 = probabilities - y
        dW2 = np.outer(output, dz2)
        db2 = dz2

        doutput = dz2 @ np.transpose(W2)
        dz1 = doutput * (z1 > 0)
        dW1 = np.outer(inputs, dz1)
        db1 = dz1

        W1 = W1 - (lr * dW1)
        b1 = b1 - (lr * db1)
        W2 = W2 - (lr * dW2)
        b2 = b2 - (lr * db2)
    print(np.mean(losses))

test_images_array = test_images_array.reshape(10000, 784)
test_images_array = test_images_array / 255

predictions = []
for i in range(len(test_images_array)):
    inputs = test_images_array[i]
    label = test_labels_array[i]
    z1 = inputs @ W1 + b1
    output = np.maximum(0, z1)
    z2 = output @ W2 + b2

    exp_scores = np.exp(z2)
    total = np.sum(exp_scores)
    probabilities = exp_scores / total
    pred = np.argmax(probabilities)
    predictions.append(pred)

right = 0
for i in range(len(predictions)):
    if predictions[i] == test_labels_array[i]:
        right += 1
print(right / len(predictions))
print(confusion_matrix(test_labels_array, predictions))