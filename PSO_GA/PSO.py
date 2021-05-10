import matplotlib.pyplot as plt
from PSO_GA.utils_2 import *
from PSO_GA.utils_3 import *
import numpy as np
import random

# np.random.seed(24)

X, row, col = load_data()
print(X.shape)
vValues = values(X)
userMean = user_mean(X)
# ------------------problem Definition-----------------------------
nVar = 5  # number of Variable
VarSize = np.arange(1, nVar)  # size of variable Matrix
VarMin = -5  # Lower Bound of variable
VarMax = 5  # Upper Bound of variable

VelMax = (VarMax - VarMin) / 10  # Maximum velocity
VelMin = - VelMax  # Minimum velocity
# -----------------------PSO parameters ---------------------------

MaxIt = 100  # Maximum number of Iteration
nPop = 20  # Population Size
phi1 = 2.05
phi2 = 2.05
phi = phi1 + phi2
chi = 2 / (phi - 2 + np.sqrt(phi ** 2 - 4 * phi))

w = chi
c1 = phi1 * chi
c2 = phi2 * chi
VarRange = np.array(([0.6, 1], [0.2, 0.6], [-0.2, 0.2], [-0.6, -0.2], [-1, -.6]))
# -------------------------- Initialization --------------------------

population_position = np.zeros((nPop, nVar))
population_velocity = np.zeros((nPop, nVar))
population_Best_position = np.zeros((nPop, nVar))
population_cost = np.zeros((nPop, 1))
population_Best_cost = np.zeros((nPop, 1))
BestSol_Cost = float("inf")
BestSol_Position = []
BestSol_Cost_It = np.zeros([MaxIt, 1])
for i in range(nPop):
    for j in range(nVar):
        population_position[i, j] = np.random.uniform(VarRange[j][0], VarRange[j][1])
    population_cost[i, :] = cost_function(w=population_position[i, :], train=X, v_Value=vValues, userMean=userMean,
                                          row=row,
                                          col=col)
    population_Best_cost[i, :] = population_cost[i, :]
    if population_cost[i, :] < BestSol_Cost:
        BestSol_Cost = population_cost[i, :]
        BestSol_Position = population_position[i, :]

BestCost = np.zeros((MaxIt, 1))  # Vector to hold BestCost Values

# ------------------------------- PSO Main Loop -------------------------
for it in range(0, MaxIt):
    for i in range(0, nPop):
        # Update Velocity
        population_velocity[i, :] = \
            w * population_velocity[i, :] \
            + c1 * np.random.random(size=nVar) * \
            (population_Best_position[i, :] - population_position[i, :]) \
            + c2 * np.random.random(size=nVar) * \
            (np.array(BestSol_Position) - population_position[i, :])

        # Apply Velocity Bounds
    
        for j in range(nVar):
            if population_velocity[i, j] < VelMin:
                population_velocity[i, j] = VelMin

            if population_velocity[i, j] > VelMax:
                population_velocity[i, j] = VelMax

        # Update Position
        population_position[i, :] = population_position[i, :] + population_velocity[i, :]

        # Velocity Reflection
        for k in range(nVar):
            flag = (
                    population_position[i, k] < VarRange[k][0] or population_position[i, k] > VarRange[k][1]
            )
            if flag:
                population_velocity[i, k] = -population_velocity[i, k]
                population_position[i, k] = np.minimum(np.maximum(population_position[i, k], VarRange[k][0]),
                                                       VarRange[k][1])
        # Evaluation Update
        population_cost[i, :] = cost_function(w=population_position[i, :], train=X, v_Value=vValues, userMean=userMean,
                                              row=row,
                                              col=col)
        # Update Personal Best
        if population_cost[i, :] < population_Best_cost[i, :]:
            population_Best_cost[i, :] = population_cost[i, :]
            population_Best_position[i, :] = population_position[i, :]

            if population_Best_cost[i, :] < BestSol_Cost:
                BestSol_Cost = population_Best_cost[i, :]
                BestSol_Position = population_Best_position[i, :]

    BestSol_Cost_It[it] = BestSol_Cost
    print(f"iteration {it} MAE is: {BestSol_Cost_It[it]}")

plt.figure(figsize=(5, 5))
plt.plot(np.arange(MaxIt), BestSol_Cost_It)
plt.title(f"PSO {BestSol_Cost_It[-1]}")
plt.xlabel("Iterations")
plt.ylabel("MAE")
plt.show()
