import os
import urllib
import urllib.request
from zipfile import ZipFile
import matplotlib.pyplot as plt
from matplotlib.image import imread
#DATA DOWNLOAD 

# URL = 'https://nnfs.io/datasets/fashion_mnist_images.zip'
# FILE = 'fashion_mnist_images.zip'
# FOLDER = 'fashion_mnist_images'

# if not os.path.isfile(FILE):
#     urllib.request.urlretrieve(URL, FILE)

# with ZipFile(FILE) as zip_images:
#     zip_images.extractall(FOLDER)

# print("DONE")

labels = os.listdir('Classification_Model/fashion_mnist_images/train')
print(labels)

image_data = imread('Classification_Model/fashion_mnist_images/train/4/0011.png')
plt.imshow(image_data)
plt.show()

X = []
y =[]

for label in labels:
    for file in os.listdir(os.path.join('Classification_Model/fashion_mnist_images', 'train', label)):
        image = imread(os.path.join('Classification_Model/fashion_mnist_images/train', label, file))
        print("loading.")
        print("loading..")
        print("loading...")

        X.append(image)
        y.append(label)

print(X)