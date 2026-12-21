import numpy as np
import os
import urllib
import urllib.request
from zipfile import ZipFile
import matplotlib.pyplot as plt
from matplotlib.image import imread
import cv2

#DATA DOWNLOAD 
# URL = 'https://nnfs.io/datasets/fashion_mnist_images.zip'
# FILE = 'fashion_mnist_images.zip'
# FOLDER = 'fashion_mnist_images'
# if not os.path.isfile(FILE):
#     urllib.request.urlretrieve(URL, FILE)
# with ZipFile(FILE) as zip_images:
#     zip_images.extractall(FOLDER)

EPOCHS = 10
BATCH_SIZE = 128

def load_mnist_dataset(dataset, path):
    labels = os.listdir(os.path.join(path, dataset))

    X = []
    y =[]
    count = 0

    for label in labels:
        for file in os.listdir(os.path.join(path, dataset, label)):
            image = cv2.imread(os.path.join(path, dataset, label, file), cv2.IMREAD_UNCHANGED)
            print(count)
            count+=1

            X.append(image)
            y.append(label)

    return np.array(X), np.array(y).astype('uint8')

def create_data_mnist(path):
    X, y = load_mnist_dataset('train', path)
    X_test, y_test = load_mnist_dataset('test', path)
    return X, y, X_test, y_test

X, y, X_test, y_test = create_data_mnist('Classification_Model/fashion_mnist_images')

X = (X.astype(np.float32) - 127.5) / 127.5
X_test = (X_test.astype(np.float32) - 127.5) / 127.5

X = X.reshape(X.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)

keys = np.array(range(X.shape[0]))
np.random.shuffle(keys)

X = X[keys]
y = y[keys]