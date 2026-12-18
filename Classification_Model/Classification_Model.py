import numpy as np
import nnfs
import matplotlib.pyplot as plt
from nnfs.datasets import spiral_data, vertical_data
from Classification_Model.Classification_Components import Layer_Dense, Activation_Relu, Activation_Sigmoid, Loss_BinaryCrossentropy, Optimizer_Adam, Layer_Dropout

nnfs.init()

class Model:
    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def set(self, *, loss, optimizer):
        self.loss = loss
        self.optimizer = optimizer

def train(self, X, y, *, epochs=1, print_every=1):
    for epoch in range(1, epochs+1):
        pass

X, y = spiral_data(samples=100, classes=2)
y = y.reshape(-1, 1)

dense1 = Layer_Dense(2,64, weight_regularizer_l2 = 5e-4, bias_regularizer_l2=5e-4)
activation1 = Activation_Relu()
# dropout1 = Layer_Dropout(0.1)
dense2 = Layer_Dense(64, 1)
activation2 = Activation_Sigmoid()
# loss_activaiton = Activation_Softmax_Loss_CategoricalCrossentropy()
loss_function = Loss_BinaryCrossentropy()
# optimizer = Optimizer_SGD(decay= 1e-4, momentum= 0.9)
# optimizer = Optimizer_ADAGrad(decay= 1e-4)
optimizer = Optimizer_Adam(decay= 5e-7)

Model.set(loss = Loss_BinaryCrossentropy, optimizer = Optimizer_Adam(learning_rate = 0.001, decay= 5e-7))
