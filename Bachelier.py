#Code for bachelier model simulation
# dF_t = sigma*dW_t

# @time T our payoff is C_T = max(F_T-K,0)  (Deterministic function) (Not random)
# but we don't know the future (i.e we dont know F_T @ T = 0 so we need to get the expectation)
# C_0 = E[max(F_T - K,0)] = E[max(F_0 + sigma*W_T)] = E[max(F_0 + sigma*sqrt(T)*Z)]
# where Z ~ N(0,1)
# Can now introduce an indicator function instead of the max


import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def bach(F,K,sigma,T):
    t1 = (F - K)*norm.cdf((F-K)/(sigma*np.sqrt(T)))
    t2 = sigma*np.sqrt(T) * norm.cdf((F-K)/(sigma*np.sqrt(T)))
    return t1 + t2

def sim(F_0,T,sigma,N, M):
    prices = np.zeros((N+1,M))
    prices[0,] = F_0
    dt = T/N
    for m in range(M):
        for i in range(1,N+1):
            prices[i,m] = prices[i-1,m] + sigma*np.sqrt(dt)*np.random.normal(0,1)
    return prices

def payoff(F_0,K,sigma,T,N,M):
    sims = sim(F_0,T,sigma,N, M)
    outcomes = np.zeros(M)
    for i in range(M):
        outcomes[i] = max(sims[-1,i]-K,0)
    return np.mean(outcomes)


prices =sim(5,1,.2,1000,100)

plt.plot(prices)

plt.show()



