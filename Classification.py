import numpy as np
import nnfs
import matplotlib.pyplot as plt
from nnfs.datasets import spiral_data, vertical_data
from Classification_Model.Classification_Components import Layer_Dense, Activation_Relu, Activation_Sigmoid, Loss_BinaryCrossentropy, Optimizer_Adam, Layer_Dropout, Activation_Softmax_Loss_CategoricalCrossentropy, Layer_Input, Loss_CategoricleCrossentropy, Accuracy_Categorical

nnfs.init()

class Model:
    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def set(self, *, loss, optimizer, accuracy):
        self.loss = loss
        self.optimizer = optimizer
        self.accuracy = accuracy

    def train(self, X, y, *, epochs=1, print_every=1):
        for epoch in range(1, epochs+1):
            output = self.forward(X)

            data_loss, regularization_loss = self.loss.calculate(output, y, include_regularization=True)
            loss = data_loss + regularization_loss

            predictions = self.output_layer_activation.activation.predictions(output)
            accuracy = self.accuracy.calculate(predictions, y)

            self.backward(output, y)

            self.optimizer.pre_update_params()
            for layer in self.trainable_layers:
                self.optimizer.update_params(layer)
            self.optimizer.post_update_params()

            if not epoch % print_every:
                print(f'epoch: {epoch}, ' + f'acc: {accuracy:.3f}, ' + f'loss: {loss:.3f}, ' + f'reg_loss:{regularization_loss:.3f}, ' + f'data_loss:{data_loss:.3f}, ' + f'lr: {self.optimizer.current_learning_rate:.4f}')


    def forward(self, X):
        self.input_layer.forward(X, training=True)
        for layer in self.layers:
            layer.forward(layer.prev.output, training=True)

        self.output_layer_activation.forward(self.layers[-1].output, training=True)

        # return layer.output
        return self.output_layer_activation.output

    def backward(self, output, y):
        # self.loss.backward(output, y)
        self.output_layer_activation.backward(output, y)

        for layer in reversed(self.layers):
            layer.backward(layer.next.dinputs)

    def finalize(self):
        self.input_layer = Layer_Input()
        self.output_layer_activation = Activation_Softmax_Loss_CategoricalCrossentropy()

        layer_count = len(self.layers)

        self.trainable_layers = []

        for i in range(layer_count):
            if i==0:
                self.layers[i].prev  = self.input_layer
                self.layers[i].next = self.layers[i+1]
            elif i < layer_count -1:
                self.layers[i].prev = self.layers[i-1]
                self.layers[i].next = self.layers[i+1]
            else:
                self.layers[i].prev = self.layers[i-1]
                #this would normally point to self.loss
                self.layers[i].next = self.output_layer_activation
                # self.output_layer_activation = self.layers[i]

            if hasattr(self.layers[i], 'weights'):
                self.trainable_layers.append(self.layers[i])

        self.loss.remember_trainable_layers(self.trainable_layers)

X, y = spiral_data(samples=1000, classes=3)

model = Model()

model.add(Layer_Dense(2,64, weight_regularizer_l2 = 5e-4, bias_regularizer_l2=5e-4))
model.add(Activation_Relu())
# model.add(Layer_Dropout(0.1))
model.add(Layer_Dense(64, 3))

model.set(loss = Loss_CategoricleCrossentropy(), optimizer = Optimizer_Adam(learning_rate = 0.01, decay= 1e-5), accuracy = Accuracy_Categorical())
model.finalize()
model.train(X, y, epochs=10000, print_every=100)