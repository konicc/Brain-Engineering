import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

print('Loading the MNIST dataset...')
dataset = pd.read_csv('mnist_train.csv')
X = dataset[:6000].drop(['label'], axis=1).to_numpy()  # numpy array type
y = dataset[:6000]['label'].to_list()                  # list type
data_size = len(y)
train_data_size = int(data_size*0.9)
X_train = X[:train_data_size,:]
y_train = y[:train_data_size]
X_val = X[train_data_size:,:]
y_val = y[train_data_size:]
test_dataset = pd.read_csv('mnist_test.csv')
X_test = dataset.drop(['label'], axis=1).to_numpy()[:1000,:]  # numpy array type
y_test = dataset['label'].to_list()[:1000]
num_class = len(np.unique(y_train))
print('Successfully loaded!')
print('******** data information ********')
print('train data shape:', X_train.shape)
print('train labels shape:', len(y_train))
print('validation data shape:', X_val.shape)
print('validation labels shape:', len(y_val))
print('test data shape:', X_test.shape)
print('test labels shape:', len(y_test))
print('the number of classes:', num_class)
print('**********************************')