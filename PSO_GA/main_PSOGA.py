import random
from PSO_GA.utils_1 import crossover, mutate
from PSO_GA.utils_2 import values, user_mean, load_data
from PSO_GA.utils_3 import cost_function
import matplotlib.pyplot as plt
from termcolor import colored
import numpy as np

# np.random.seed(24)

# load data
X, row, col = load_data()
print(X.shape)
vValues = values(X)
userMean = user_mean(X)

# ------------------problem Definition-------------------------
nVar = 5  # number of Variable

VarMin = -1  # Lower Bound of variable
VarMax = 1  # Upper Bound of variable

VelMax = (VarMax - VarMin) / 10  # Maximum velocity
VelMin = - VelMax  # Minimum velocity

VarRange = np.array(([0.6, 1], [0.2, 0.6], [-0.2, 0.2], [-0.6, -0.2], [-1, -.6]))  # Variation Range of Positions
# VarRange = np.array(([-1, 1], [-1, 1], [-1, 1], [-1, 1], [-1, 1]))  # Variation Range of Variables
# -----------------------PSO - GA parameters ---------------------------

MaxIt = 100  # Maximum number of Iteration
nPop = 20  # Population Size
phi1 = 2.05
phi2 = 2.05
phi = phi1 + phi2
chi = 2 / (phi - 2 + np.sqrt(phi ** 2 - 4 * phi))

w = chi
c1 = phi1 * chi
c2 = phi2 * chi

pCrossover = 0.7  # Crossover Percentage
nCrossover = np.round((pCrossover * nPop) / 2) * 2  # Number of parents
pMutation = 0.2  # Mutation Percentage
nMutation = np.round(pMutation * nPop)  # Number of Mutants

# -------------------------- Initialization ---------------------
population_position = np.zeros((nPop, nVar))  # position
population_velocity = np.zeros((nPop, nVar))  # velocity
population_cost = np.zeros((nPop, 1))
population_Best_position = np.zeros((nPop, nVar))  # Best
population_Best_cost = np.zeros((nPop, 1))
BestSol_Cost = float("inf")  # global Best cost
BestSol_Position = []
# initializing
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

ordered_costs = sorted(population_cost)
ordered_costs_index = sorted(range(len(population_cost)), key=lambda index: population_cost[index])
population_position = population_position[ordered_costs_index]

BestCost_It = np.zeros((MaxIt, 1))  # Vector to hold BestCost Values

# ------------------------------- PSO Main Loop -------------------------
for it in range(0, MaxIt):
    for psoit in range(0, 2):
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
                        population_position[i, k] < VarRange[k][0] or population_position[i, k] > VarRange[k][1])
                if flag:
                    population_velocity[i, k] = -population_velocity[i, k]
                    population_position[i, k] = np.minimum(np.maximum(population_position[i, k], VarRange[k][0]),
                                                           VarRange[k][1])

            # Evaluation Update
            population_cost[i, :] = cost_function(w=population_position[i, :], train=X, v_Value=vValues,
                                                  userMean=userMean, row=row,
                                                  col=col)

            # Update Personal Best
            if population_cost[i, :] < population_Best_cost[i, :]:
                population_Best_cost[i, :] = population_cost[i, :]
                population_Best_position[i, :] = population_position[i, :]

                if population_Best_cost[i, :] < BestSol_Cost:
                    BestSol_Cost = population_Best_cost[i, :]
                    BestSol_Position = population_Best_position[i, :]

    # GA
    for gait in range(0, 1):
        cost_c = np.zeros((int(nCrossover), 1))
        popc = np.zeros((int(nCrossover), nVar))
        population_Best_position_crossover = np.zeros((int(nCrossover), nVar))
        population_Best_cost_crossover = np.zeros((int(nCrossover), 1))
        population_velocity_crossover = np.zeros((int(nCrossover), nVar))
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

            cost_c[k, 0] = cost_function(popc[k, :], train=X, v_Value=vValues, userMean=userMean, row=row,
                                         col=col)
            cost_c[k + 1, 0] = cost_function(popc[k + 1, :], train=X, v_Value=vValues, userMean=userMean, row=row,
                                             col=col)

            if population_Best_cost[i1, :] < population_Best_cost[i2, :]:
                population_Best_position_crossover[k, :] = population_Best_position[i1, :]
                population_Best_cost_crossover[k, :] = population_Best_cost[i1, :]
                population_Best_position_crossover[k + 1, :] = population_Best_position[i1, :]
                population_Best_cost_crossover[k + 1, :] = population_Best_cost[i1, :]

            else:
                population_Best_position_crossover[k, :] = population_Best_position[i2, :]
                population_Best_cost_crossover[k, :] = population_Best_cost[i2, :]
                population_Best_cost_crossover[k + 1, :] = population_Best_cost[i2, :]
                population_Best_position_crossover[k + 1, :] = population_Best_position[i2, :]

            if np.random.random() < 0.5:
                population_velocity_crossover[k, :] = population_velocity[i1, :]
                population_velocity_crossover[k + 1, :] = population_velocity[i2, :]

            else:
                population_velocity_crossover[k, :] = population_velocity[i2, :]
                population_velocity_crossover[k + 1, :] = population_velocity[i1, :]

        # Mutation
        cost_m = np.zeros((int(nMutation), 1))
        popm = []
        population_velocity_mutation = np.zeros((int(nMutation), nVar))
        population_Best_position_mutation = np.zeros((int(nMutation), nVar))
        for k in range(int(nMutation)):
            i = random.randint(0, nPop - 1)
            p = population_position[i]
            popm.append(mutate(p, VarRange))
            cost_m[k] = cost_function(popm[k], train=X, v_Value=vValues, userMean=userMean, row=row,
                                      col=col)
            population_Best_position_mutation[k, :] = population_Best_position[i, :]
            population_velocity_mutation[k, :] = population_velocity[i, :]

        popc = np.array(popc)
        popm = np.array(popm)

        population_position = np.append(population_position, popc, axis=0)
        population_position = np.append(population_position, popm, axis=0)
        population_Best_position = np.append(population_Best_position, population_Best_position_crossover, axis=0)
        population_Best_position = np.append(population_Best_position, population_Best_position_mutation, axis=0)

        population_velocity = np.append(population_velocity, population_velocity_crossover, axis=0)
        population_velocity = np.append(population_velocity, population_velocity_mutation, axis=0)

        population_cost = np.append(population_cost, cost_c, axis=0)
        population_cost = np.append(population_cost, cost_m, axis=0)

        # sort
        ordered_costs_index = sorted(range(len(population_cost)), key=lambda index: population_cost[index])
        population_cost = sorted(population_cost)

        population_position = population_position[ordered_costs_index]
        population_Best_position = population_Best_position[ordered_costs_index]
        population_velocity = population_velocity[ordered_costs_index]
        # population_Best_cost=population_Best_cost[ordered_costs_index]

        # store Best Solution
    population_position = np.delete(population_position, np.s_[nPop:], axis=0)
    population_cost = np.delete(population_cost, np.s_[nPop:], axis=0)

    population_Best_position = np.delete(population_Best_position, np.s_[nPop:], axis=0)
    population_velocity = np.delete(population_velocity, np.s_[nPop:], axis=0)

    BestCost_It[it] = cost_function(population_Best_position[0], train=X, v_Value=vValues, userMean=userMean, row=row,
                                    col=col)

    print(colored(f'-------------- iteration {it + 1} -------------', color='green'))
    print(f"Best MAE: {BestCost_It[it]}")
    print(f"Best Position: {population_Best_position[0]}")

plt.figure(figsize=(5, 5))
plt.plot(np.arange(MaxIt), BestCost_It)
plt.title(f"PSOGA {BestCost_It[-1]}")
plt.xlabel("Iterations")
plt.ylabel("MAE")
plt.show()
