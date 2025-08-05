# Neural network handdrawn numbers guesser

This project lets you train neural network on MNIST dataset and test it on prepared 10000 images or your own handdrawn numbers

## Features: 
- The whole network is built from scratch only on NumPy
- Visualized loss and accuracy after training
- Simple architecture: 784-128-32-10 

## Installation
Before working with project you will need to install packages in requirements.txt

## How to work with project:
1. Install packages: pip install -r requirements.txt
2. Run downloader.py - downloads data and creates necessary folders
3. Go to src/ and run nn_training.py - trains network and saves parameters
4. Go to src/ and run plot.py - shows plots for loss and accuracy changes during training
5. Go to src/ and run nn_testing.py - checks the accuracy of neural network on test data
6. Go to src/ and run pygam.py - tests the neural network on your own handdrawn digits