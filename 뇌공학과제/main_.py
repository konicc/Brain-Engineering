'''
Introduction to neural engineering  (Fall, 2023)
Implementation of mnist data classification using multi-perceptron (MLP)
'''


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

"*********************** Edit ***************************"
def sigmoid(y):

    return 1 / (1 + np.exp(-y))

def softmax(y):

    x = y - np.max(y)
    exp = np.exp(x)
    result = exp / np.sum(exp)

    return result

def predict(output):

    return np.argmax(output, axis=1)

def count_correct(prediction, label):

    return np.sum(prediction == label)

"*********************** Edit ***************************"

"*********************** Do not change this part ***************************"
def feedforward(X, W1, W2, W3, W4, W5):
    Z1 = np.matmul(X, W1)
    a1 = sigmoid(Z1)
    Z2 = np.matmul(a1, W2)
    a2 = sigmoid(Z2)
    Z3 = np.matmul(a2, W3)
    a3 = sigmoid(Z3)
    Z4 = np.matmul(a3, W4)
    a4 = sigmoid(Z4)

    Z = np.matmul(a4, W5)

    return a1, a2, a3, a4, Z

def cross_entropy(label, output, w1, w2, w3, w4, w5, lambda_):
    loss = -np.sum([np.log(output[i, target]) for i, target in enumerate(label)])
    regularization = lambda_/2*(np.sum(w1**2)+np.sum(w2**2)+np.sum(w3**2)+np.sum(w4**2)+np.sum(w5**2))

    return loss + regularization

# function to compute gradients using back-propagation
def Gradient(output, data, w1, w2, w3, w4, w5, a1, a2, a3, a4, label, lambda_):
    one_hot = np.zeros((data.shape[0], num_class))
    for i in range(data.shape[0]):
        one_hot[i, label[i]] = 1

    dw5 = np.matmul(a4.T, (output-one_hot)) + lambda_ * w5
    dw4 = np.matmul(a3.T, np.matmul(output-one_hot, w5.T)*a4*(1-a4)) + lambda_ * w4
    dw3 = np.matmul(a2.T, np.matmul(np.matmul(output-one_hot, w5.T)*a4*(1-a4), w4.T)*a3*(1-a3)) + lambda_ * w3
    dw2 = np.matmul(a1.T, np.matmul(np.matmul(np.matmul(output-one_hot, w5.T)*a4*(1-a4), w4.T)*a3*(1-a3), w3.T) * a2 * (1 - a2)) + lambda_ * w2
    dw1 = np.matmul(data.T, np.matmul(np.matmul(np.matmul(np.matmul(output-one_hot, w5.T)*a4*(1-a4), w4.T)*a3*(1-a3), w3.T) * a2 * (1 - a2), w2.T) * a1 * (1 - a1)) + lambda_ * w1
    return dw1, dw2, dw3, dw4, dw5





'''Main'''
# Load Data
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
"*********************** Do not change this part ***************************"


"*********************** Edit ***************************"
# Construct network
# 1) Initialization
# 1-1) hyper-parameters setting

input_size = 784
hidden_layer_size1 = 256
hidden_layer_size2 = 128
hidden_layer_size3 = 64
hidden_layer_size4 = 32
output_size = num_class

learning_rate = 0.001
epochs = 100
batch_size = 100
lambda_ = 0.0001

# 1-2) weights initialization

W1 = np.random.randn(input_size, hidden_layer_size1) * np.sqrt(2 / input_size)
W2 = np.random.randn(hidden_layer_size1, hidden_layer_size2) * np.sqrt(2 / hidden_layer_size1)
W3 = np.random.randn(hidden_layer_size2, hidden_layer_size3) * np.sqrt(2 / hidden_layer_size2)
W4 = np.random.randn(hidden_layer_size3, hidden_layer_size4) * np.sqrt(2 / hidden_layer_size3)
W5 = np.random.randn(hidden_layer_size4, output_size) * np.sqrt(2 / hidden_layer_size4)

# 2) Learning
losses_tr = []
losses_val = []
accs_tr = []
accs_val = []

learning_rate = 0.01
decay_rate = 0.95

for epoch in range(epochs):

    learning_rate *= decay_rate

    print('Epoch: ', epoch+1 )
    correct_tr = 0
    loss_tr = 0

    correct_val = 0
    loss_val = 0

    # Training
    for i in range(0, len(X_train), batch_size):
        x_train_batch = X_train[i:i+batch_size,:]
        y_train_batch = np.array(y_train[i:i+batch_size])
        
        a1, a2, a3, a4, h1 = feedforward(x_train_batch, W1, W2, W3, W4, W5)
        x_train_output = softmax(h1)
        loss = cross_entropy(np.array(y_train_batch), x_train_output, W1, W2, W3, W4, W5, lambda_)
        x_train_prediction = predict(h1)
        loss_tr += loss
        correct_tr += count_correct(x_train_prediction, np.array(y_train_batch))

        # GetGradient
        dw1, dw2, dw3, dw4, dw5 = Gradient(x_train_output, x_train_batch, W1, W2, W3, W4, W5, a1, a2, a3, a4, y_train_batch, lambda_)

        # Weights update
        W1 = W1-(learning_rate*dw1)
        W2 = W2-(learning_rate*dw2)
        W3 = W3-(learning_rate*dw3)
        W4 = W4-(learning_rate*dw4)
        W5 = W5-(learning_rate*dw5)

    # Validation
    for i in range(0, len(X_val), batch_size):
        x_val_batch = X_val[i:i+batch_size,:]
        y_val_batch = np.array(y_val[i:i+batch_size])

        aa1, aa2, aa3, aa4, hh1 = feedforward(x_val_batch, W1, W2, W3, W4, W5)
        x_val_output = softmax(hh1)
        loss = cross_entropy(np.array(y_val_batch), x_val_output, W1, W2, W3, W4, W5, lambda_)
        x_val_prediction = predict(hh1)
        loss_val += loss
        correct_val += count_correct(x_val_prediction, np.array(y_val_batch))


    # Get training accuracy
    accuracy_tr = correct_tr/len(y_train) * 100
    loss_tr = loss_tr/len(y_train)
    print("Train_loss: %.02f" % loss_tr)
    print("Train_acc: %.02f %%" % accuracy_tr)

    # Get validation accuracy
    accuracy_val = correct_val/len(y_val) * 100
    loss_val = loss_val/len(y_val)
    print("Validation_loss: %.02f" % loss_val)
    print("Validation_acc: %.02f %%" % accuracy_val)

    losses_tr.append(loss_tr)
    losses_val.append(loss_val)
    accs_tr.append(accuracy_tr)
    accs_val.append(accuracy_val)


## Show results

# Plot loss and accuracy curve

#loss curve
plt.figure()

plt.plot(losses_tr)
plt.plot(losses_val)
plt.xlabel("epoch")
plt.ylabel("loss")

plt.show()

#accuracy curve
plt.figure()

plt.plot(accs_tr)
plt.plot(accs_val)
plt.xlabel("epoch")
plt.ylabel("accuracy")

plt.show()

# Test
# Calculate test accuracy (final accuracy)
loss_test = 0
correct_test = 0
for i in range(0, len(X_test), batch_size):
    x_test_batch = X_test[i:i+batch_size,:]
    y_test_batch = np.array(y_test[i:i+batch_size])

    aaa1, aaa2, aaa3, aaa4, hhh1 = feedforward(x_test_batch, W1, W2, W3, W4, W5)
    x_test_output = softmax(hhh1)
    loss = cross_entropy(np.array(y_test_batch), x_test_output, W1, W2, W3, W4, W5, lambda_)
    x_test_prediction = predict(hhh1)
    loss_test += loss
    correct_test += count_correct(x_test_prediction, np.array(y_test_batch))

accuracy_test = correct_test / len(y_test) * 100
loss_test = loss_test / len(y_test)
print("Test accuracy: %.02f %%" % accuracy_test)

"*********************** Edit ***************************"