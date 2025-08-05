import kagglehub
import os
import shutil

os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)

path = kagglehub.dataset_download("oddrationale/mnist-in-csv")
print("Path to dataset files:", path)
print("Files will be copied to data/")

for file in os.listdir(path):
    shutil.copy2(os.path.join(path, file), "data/")
