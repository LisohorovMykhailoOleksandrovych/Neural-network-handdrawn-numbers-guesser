from matplotlib import pyplot as plt
import numpy as np

accuracy_history = np.load("model/accuracy_history.npy")
loss_history = np.load("model/loss_history.npy")

epochs = range(len(accuracy_history))  

plt.figure(figsize=(8, 6))  


plt.subplot(2, 1, 1)
plt.plot(epochs, accuracy_history, 'b', linewidth=2, marker='o')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True, alpha=0.4)


plt.subplot(2, 1, 2)
plt.plot(epochs, loss_history, 'r', linewidth=2, marker='o')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.4)

plt.tight_layout() 
plt.show()