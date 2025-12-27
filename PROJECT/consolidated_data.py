import cv2
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

data_dir = 'data'
img_dir = 'images'

image_data, labels = [], []

for file in os.listdir(img_dir):
    if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    path = os.path.join(img_dir, file)
    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.cvtColor(cv2.resize(img, (100, 100)), cv2.COLOR_BGR2GRAY)
    image_data.append(img)
    labels.append(file.split('_')[0])

image_data = np.array(image_data)
labels = np.array(labels)

print("Images shape:", image_data.shape)
print("Labels:", labels)

if len(image_data) > 60:
    plt.imshow(image_data[60], cmap='gray')
    plt.title(labels[60])
    plt.show()

os.makedirs(data_dir, exist_ok=True)
pickle.dump(image_data, open(os.path.join(data_dir, 'images.p'), 'wb'))
pickle.dump(labels, open(os.path.join(data_dir, 'labels.p'), 'wb'))