import random
import numpy as np

"""
 crossover and mutation functions for genetic algorithm
"""


def crossover(x1, x2):
    # VarMin = min(VarRange)
    # VarMax = max(VarRange)

    delta = 0.1
    alpha = np.random.uniform(-delta, 1 + delta, len(x1))

    y1 = (alpha * x1.T) + ((1 - alpha) * x2.T)
    y2 = (alpha * x2.T) + ((1 - alpha) * x1.T)

    # y1 = np.minimum(np.maximum(y1, VarMin), VarMax)
    # y2 = np.minimum(np.maximum(y2, VarMin), VarMax)

    return y1, y2


def mutate(x, VarRange):
    nVar = len(x)
    j = random.randint(0, nVar - 1)
    VarMin = VarRange[j][0]
    VarMax = VarRange[j][1]
    sigma = (VarMax - VarMin) / 10
    y = x
    y[j] = x[j] + (sigma * np.random.randn())
    y = np.minimum(np.maximum(y, VarMin), VarMax)
    return y
