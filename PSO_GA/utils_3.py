import numpy as np

"""
fitness
"""
M = 5  # most score
m = 1  # least score


# compute cost
def cost_function(w, train, v_Value, userMean, row, col):
    p = np.zeros((train.shape))
    simulated = np.zeros((train.shape[1], train.shape[1]))
    for a in range(train.shape[1] - 1):
        for u in range(a + 1, train.shape[1]):
            if u != a:
                sim = 1 / (M - m + 1) * w.dot(v_Value[a, :, u])
            else:
                sim = 0
            simulated[a, u] = simulated[u, a] = sim
        indexes = sorted(range(len(simulated[a, :])), key=lambda index: simulated[a, index])[-1:-6:-1]
        neighbours = sorted(simulated[a, :])[-1:-6:-1]
        for i in range(0, train.shape[0]):
            if train[i, a] != 0 and sum(neighbours) != 0:
                p[i, a] = userMean[:, a] + (np.sum(neighbours * (train[i, indexes] - userMean[:, indexes]))) / np.sum(
                    neighbours)
    a = np.sum(np.abs(p - userMean), axis=0) / row
    MAE = np.sum(a) / col
    return MAE
