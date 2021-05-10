import matplotlib.pyplot as plt
from PSO_GA.utils_1 import *
from PSO_GA.utils_2 import *
from PSO_GA.utils_3 import *
import numpy as np
import random

# np.random.seed(24)
X, row, col = load_data()
print(X.shape)
vValues = values(X)
userMean = user_mean(X)

# problem definition
nVar = 5  # number of Variable
VarSize = np.arange(1, nVar)  # size of variable Matrix
VarMin = -1  # Lower Bound of variable
VarMax = 1  # Upper Bound of variable
VarRange = np.array(([0.6, 1], [0.2, 0.6], [-0.2, 0.2], [-0.6, -0.2], [-1, -.6]))  # Variation Range of Variables

# ------------------------------- G_Algorithm -------------------------------------

MaxIt = 100  # Maximum number of Iteration
nPop = 20  # Population Size
pCrossover = 0.7  # Crossover Percentage
nCrossover = np.round((pCrossover * nPop) / 2) * 2  # Number of parents
pMutation = 0.2  # Mutation Percentage
nMutation = np.round(pMutation * nPop)  # Number of Mutants
BestSol_Cost = float("inf")
# ------------------------- Initialize Positions ------------------------------------

population_position = np.zeros((nPop, nVar))
population_cost = np.zeros((nPop, 1))

for i in range(nPop):
    for j in range(nVar):
        population_position[i, j] = np.random.uniform(VarRange[j][0], VarRange[j][1])
    population_cost[i, :] = cost_function(w=population_position[i, :], train=X, v_Value=vValues, userMean=userMean,
                                          row=row,
                                          col=col)
    if population_cost[i, :] < BestSol_Cost:
        BestSol_Cost = population_cost[i, :]
        BestSol_Position = population_position[i, :]
# ------------------------- sort Population ------------------------------------------

ordered_costs = sorted(population_cost)

ordered_costs_index = sorted(range(len(population_cost)), key=lambda index: population_cost[index])
population_position = population_position[ordered_costs_index]
# store Best Solution
BestSol = population_position[0]

# Store Best Cost
BestCost = np.zeros([MaxIt, 1])

# GA Main Loop
for it in range(MaxIt):
    # Crossover
    cost_c = np.zeros((int(nCrossover), 1))
    popc = np.zeros((int(nCrossover), nVar))
    for k in range(0, int(nCrossover), 2):
        i1 = random.randint(0, nPop - 1)
        i2 = random.randint(0, nPop - 1)

        p1 = population_position[i1]
        p2 = population_position[i2]
        p1 = p1.reshape(len(p1), 1)
        p2 = p2.reshape(len(p2), 1)

        a, b = crossover(p1, p2)

        popc[k, :] = list(a.T)
        popc[k + 1, :] = list(b.T)

        cost_c[k, 0] = cost_function(w=popc[k, :], train=X, v_Value=vValues, userMean=userMean,
                                     row=row,
                                     col=col)
        cost_c[k + 1, 0] = cost_function(w=popc[k + 1, :], train=X, v_Value=vValues, userMean=userMean,
                                         row=row,
                                         col=col)
    # Mutation
    cost_m = np.zeros((int(nMutation), 1))
    popm = []
    for k in range(int(nMutation)):
        i = random.randint(0, nPop - 1)
        p = population_position[i]
        popm.append(mutate(p, VarRange))
        cost_m[k] = cost_function(w=np.array(popm[k]), train=X, v_Value=vValues, userMean=userMean,
                                  row=row,
                                  col=col)
    popc = np.array(popc)
    popm = np.array(popm)

    population_position = np.append(population_position, popc, axis=0)
    population_position = np.append(population_position, popm, axis=0)
    population_cost = np.append(population_cost, cost_c, axis=0)
    population_cost = np.append(population_cost, cost_m, axis=0)

    # sort
    ordered_costs_index = sorted(range(len(population_cost)), key=lambda index: population_cost[index])
    population_cost = sorted(population_cost)
    population_position = population_position[ordered_costs_index]
    # store Best Solution
    BestSol = population_position[0]  # best position in current iteration
    BestCost[it] = population_cost[0]  # best cost in current iteration
    population_position = np.delete(population_position, np.s_[nPop:], axis=0)
    population_cost = np.delete(population_cost, np.s_[nPop:], axis=0)

    print(f"iteration {it} MAE is: {BestCost[it]}")

plt.figure(figsize=(10, 10), dpi=80)
plt.plot(np.arange(MaxIt), BestCost)
plt.title(f"GA {BestCost[-1]}")
plt.xlabel("Iterations")
plt.ylabel("MAE")
plt.show()
