import numpy as np
import nnfs
import matplotlib.pyplot as plt
from nnfs.datasets import sine_data
from Regression_Model.Regression_Components import Layer_Dense, Activation_Relu, Activation_Linear, Loss_MeanSquaredError, Optimizer_Adam, Layer_Input, Accuracy_Regression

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
        self.accuracy.init(y)
        for epoch in range(1, epochs+1):
            output = self.forward(X)

            data_loss, regularization_loss = self.loss.calculate(output, y)
            loss = data_loss + regularization_loss

            predictions = self.output_layer_activation.predictions(output)
            accuracy = self.accuracy.calculate(predictions, y)

            self.backward(output, y)

            self.optimizer.pre_update_params()
            for layer in self.trainable_layers:
                self.optimizer.update_params(layer)
            self.optimizer.post_update_params()

            if not epoch % print_every:
                print(f'epoch: {epoch}, ' + f'acc: {accuracy:.4f}, ' + f'loss: {loss:.3f}, ' + f'reg_loss:{regularization_loss:.10f}, ' + f'data_loss:{data_loss:.10f}, ' + f'lr: {self.optimizer.current_learning_rate:.4f}')

            if epoch == 2400:
                errors = np.abs(output - y)

                print("Precision:", self.accuracy.precision)
                print("MSE:", np.mean(errors**2))
                print("MAE:", np.mean(errors))
                print("Max error:", np.max(errors))
                print("Accuracy:", np.mean(errors < self.accuracy.precision))

                print("X shape:", X.shape)
                print("Y shape:", y.shape)
                print("Output shape:", output.shape)

        plt.plot(X, y)
        plt.plot(X, output)
        plt.show()
    def forward(self, X):
        self.input_layer.forward(X)
        for layer in self.layers:
            layer.forward(layer.prev.output)
        return layer.output

    def backward(self, output, y):
        self.loss.backward(output, y)

        for layer in reversed(self.layers):
            layer.backward(layer.next.dinputs)

    def finalize(self):
        self.input_layer = Layer_Input()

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
                self.layers[i].next = self.loss
                self.output_layer_activation = self.layers[i]

            if hasattr(self.layers[i], 'weights'):
                self.trainable_layers.append(self.layers[i])

        self.loss.remember_trainable_layers(self.trainable_layers)

X, y = sine_data()

model = Model()

model.add(Layer_Dense(1,64))
model.add(Activation_Relu())
model.add(Layer_Dense(64, 64))
model.add(Activation_Relu())
model.add(Layer_Dense(64, 1))
model.add(Activation_Linear())

model.set(loss = Loss_MeanSquaredError(), optimizer = Optimizer_Adam(learning_rate = 0.0025, decay= 1e-3), accuracy = Accuracy_Regression())
model.finalize()
model.train(X, y, epochs=10000, print_every=100)

