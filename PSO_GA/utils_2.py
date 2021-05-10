import numpy as np
import pandas as pd
"""
compute union values and user mean 
"""

# data
fileData = pd.read_csv('dataaset.csv')
fileData = fileData.values


def load_data():
    data = np.zeros((1683, 944))
    for i in range(np.shape(fileData)[0]):
        data[fileData[i][1], fileData[i][0]] = fileData[i][2]
    # split train-test data
    rows, cols = np.shape(data)
    print(f"number of movies: {rows}, number of users {cols}")
    Indices = np.random.permutation(rows)
    t = int(rows * 0.8)
    train = data[Indices[0:t], :]
    test = data[Indices[t:], :]
    train = train[:350, :200]
    return train, rows, cols


# return union value score of users
def Person(data, i, j):
    v = np.zeros((5,))
    B = 0
    for k in range(data.shape[0]):
        if data[k, i] > 0 and data[k, j] > 0:
            B += 1
            if abs(data[k, i] - data[k, j]) == 0:
                v[0] += 1
            elif abs(data[k, i] - data[k, j]) == 1:
                v[1] += 1

            elif abs(data[k, i] - data[k, j]) == 2:
                v[2] += 1

            elif abs(data[k, i] - data[k, j]) == 3:
                v[3] += 1

            elif abs(data[k, i] - data[k, j]) == 4:
                v[4] += 1
    if B != 0:
        v = (1 / B) * v

    return v


# v
def values(train):
    v_Value = np.zeros((train.shape[1], 5, train.shape[1]))
    for i in range(train.shape[1] - 1):
        for j in range(i + 1, train.shape[1] - 1):
            v_Value[i, :, j] = Person(train, i, j)
    return v_Value


# mean_user
def user_mean(train):
    userMean = np.zeros((1, train.shape[1]))
    for i in range(train.shape[1]):
        d = train[:, i]
        non_zero = [float(i) for i in d if i > 0]
        if len(non_zero) != 0:
            userMean[:, i] = np.sum(non_zero) / len(non_zero)
        else:
            userMean[:, i] = 0
    return userMean
