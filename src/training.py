import numpy as np
from preprocess_for_training import MNIST
from utils import relu, relu_derivative, softmax
import os

os.makedirs("model", exist_ok=True)

mnist = MNIST('data/') 
X_train = mnist.format_images(mnist.train_images)
Y_train = mnist.one_hot_encode_labels(mnist.train_labels)


learning_rate = 0.1
epochs = 9
batch_size = 256
num_batches = X_train.shape[0] // batch_size

#architecture: input: 784 (28x28 pixels) - 128 - 32 - output: 10 (probability of 0-9))
w1 = np.random.randn(784, 128) * np.sqrt(2.0/784) # Xavier initialization
w2 = np.random.randn(128, 32)* np.sqrt(2.0/128) # Xavier initialization
w3 = np.random.randn(32, 10)* np.sqrt(2.0/32) # Xavier initialization
b1 = np.zeros((1, 128))
b2 = np.zeros((1, 32))
b3 = np.zeros((1, 10))


loss_history = []
accuracy_history = []


for epoch in range(epochs):
    cur_lr = learning_rate

    #shuffling data to avoid overfitting
    indices = np.arange(X_train.shape[0])
    np.random.shuffle(indices)
    X_shuffled = X_train[indices]
    y_shuffled = Y_train[indices]

    epoch_loss = []
    epoch_accuracy = []
    
    for i in range(num_batches):
        start = i * batch_size
        end = start + batch_size
        X_batch = X_shuffled[start:end]
        y_batch_1hot = y_shuffled[start:end]

        #forward pass
        z1 = X_batch.dot(w1) + b1
        l1 = relu(z1)
        z2 = l1.dot(w2) + b2
        l2 = relu(z2)
        z3 = l2.dot(w3) + b3
        l3 = softmax(z3)

        
        loss = -np.sum(y_batch_1hot * np.log(l3 + 1e-8)) / batch_size
        epoch_loss.append(loss)

        pred_classes = np.argmax(l3, axis=1)
        true_classes = np.argmax(y_batch_1hot, axis=1)
        accuracy = np.mean(true_classes == pred_classes)
        epoch_accuracy.append(accuracy)


        #back propagation
        delta3 = l3 - y_batch_1hot
        grad_w3 = l2.T.dot(delta3) / batch_size
        grad_b3 = delta3.sum(axis=0, keepdims=True) / batch_size

        delta2 = delta3.dot(w3.T) * relu_derivative(z2)
        grad_w2 = l1.T.dot(delta2) / batch_size
        grad_b2 = delta2.sum(axis=0, keepdims=True) / batch_size

        delta1 = delta2.dot(w2.T) * relu_derivative(z1)
        grad_w1 = X_batch.T.dot(delta1) / batch_size
        grad_b1 = delta1.sum(axis=0, keepdims=True) / batch_size

        
        w3 -= cur_lr * grad_w3
        w2 -= cur_lr * grad_w2
        w1 -= cur_lr * grad_w1
        b3 -= cur_lr * grad_b3
        b2 -= cur_lr * grad_b2
        b1 -= cur_lr * grad_b1


    avg_epoch_loss = np.mean(epoch_loss)
    loss_history.append(avg_epoch_loss)

    avg_epoch_accuracy = np.mean(epoch_accuracy)
    accuracy_history.append(avg_epoch_accuracy)


    print(f"Epoch {epoch}, loss: {avg_epoch_loss:.6f}, accuracy: {avg_epoch_accuracy:.4f}")

np.save("model/w1",w1)
np.save("model/w2",w2)
np.save("model/w3",w3)
np.save("model/b1",b1)
np.save("model/b2",b2)
np.save("model/b3",b3)

np.save("model/loss_history",loss_history)
np.save("model/accuracy_history",accuracy_history)