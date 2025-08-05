import numpy as np


def relu(z):
    return np.maximum(0,z)

def relu_derivative(z):
    return (z>0).astype(float)

def softmax(z):
    z = np.clip(z, -500, 500)
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def neuro(X):
    #guess for one image

    w1 = np.load("model/w1.npy")
    w2 = np.load("model/w2.npy")
    w3 = np.load("model/w3.npy")
    b1 = np.load("model/b1.npy")
    b2 = np.load("model/b2.npy")
    b3 = np.load("model/b3.npy")


    #forward pass
    z1 = X.dot(w1) + b1
    l1 = relu(z1)
    z2 = l1.dot(w2) + b2
    l2 = relu(z2)
    z3 = l2.dot(w3) + b3
    l3 = softmax(z3)

    return l3