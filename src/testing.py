import numpy as np
from preprocess_for_training import MNIST
from utils import relu, softmax


mnist = MNIST('data/')
X_test = mnist.format_images(mnist.test_images)
Y_test = mnist.one_hot_encode_labels(mnist.test_labels)


w1 = np.load("model/w1.npy")
w2 = np.load("model/w2.npy")
w3 = np.load("model/w3.npy")
b1 = np.load("model/b1.npy")
b2 = np.load("model/b2.npy")
b3 = np.load("model/b3.npy")


#forward pass
z1 = X_test.dot(w1) + b1
l1 = relu(z1)
z2 = l1.dot(w2) + b2
l2 = relu(z2)
z3 = l2.dot(w3) + b3
l3 = softmax(z3)


pred = np.argmax(l3, axis=1)
true = np.argmax(Y_test, axis=1)
test_acc = np.mean(pred == true)

print(f" Accuracy on test data: {test_acc:.4f}")
