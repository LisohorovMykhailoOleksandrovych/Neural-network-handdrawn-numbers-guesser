import pandas as pd
import numpy as np

class MNIST:
    def __init__(self, path: str):
        self.path = path
        #load training data
        self.train_images = self.read_idx_images(path + 'mnist_train.csv')
        self.train_labels = self.read_idx_labels(path + 'mnist_train.csv')

        #load test data
        self.test_images = self.read_idx_images(path + 'mnist_test.csv')
        self.test_labels = self.read_idx_labels(path + 'mnist_test.csv')
       

    def read_idx_images(self, filename):
        df = pd.read_csv(filename)
        images = df.drop('label',axis =1)
        images = images.to_numpy()
            
        return images

    def read_idx_labels(self, filename):
        df = pd.read_csv(filename)
        labels = df['label']
        labels = labels.to_numpy()
            
        return labels

    def format_images(self, images): 
        #normalize pixels from 0-255 to 0-1
        X = images.astype('float32') / 255.0  

        return X
        
        
    def one_hot_encode_labels(self, labels): 
        #convert digits to vectors: e.g. 2 - [0,0,1,0,0,0,0,0,0,0]
        Y = np.eye(10)[labels]
        return Y