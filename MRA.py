import numpy as np
import time

def MRA(Positions, fobj, lb, ub, T_max):
    SearchAgents_no, dim = Positions.shape
    lb = lb * np.ones(dim)   # Lower bounds
    ub = ub * np.ones(dim)   # Upper bounds
    vLb = 0.6 * lb
    vUb = 0.6 * ub
    # initialize position vector and score for the leader
    MRLeader_pos = np.zeros(dim)
    MRLeader_score = np.inf  # change this to -np.inf for maximization problems
    # Initialize the positions of search agents
    Positions = initialization(SearchAgents_no, dim, ub, lb)
    Convergence_curve = np.zeros(T_max)
    t = 0  # Loop counter
    # Main loop
    start_time = time.time()
    while t < T_max:
        for i in range(Positions.shape[0]):
            # Return back the search agents that go beyond the boundaries of the search space
            Flag4ub = Positions[i, :] > ub
            Flag4lb = Positions[i, :] < lb
            Positions[i, :] = Positions[i, :] * (~(Flag4ub | Flag4lb)) + ub * Flag4ub + lb * Flag4lb
            v = np.random.rand(1, dim)
            # Calculate objective function for each search agent
            fitness = fobj(Positions[i, :])
            # Update the mud ring leader
            if fitness < MRLeader_score:  # Change this to > for maximization problem
                MRLeader_score = fitness
                MRLeader_pos = Positions[i, :].copy()
        a = 2 * (1 - t / T_max)  # Eq. (2) in the paper
        # Update the Position of dolphins
        for i in range(Positions.shape[0]):
            r = np.random.rand()  # r is a random number in [0,1]
            K = 2 * a * r - a  # Eq. (1) in the paper
            C = 2 * r  # parameter in Eq. (4)
            l = np.random.rand()
            for j in range(Positions.shape[1]):
                if abs(K) >= 1:
                    v = Bounds(v, vLb, vUb)
                    Positions[i, j] = Positions[i, j] + v[0, j]  # Eq. (3)
                else:
                    A = abs(C * MRLeader_pos[j] - Positions[i, j])  # Eq. (4)
                    Positions[i, :] = mu_inv(Bounds(MRLeader_pos[j] * np.sin(l * 2 * np.pi) - K * A, lb, ub), np.random.rand())  # Eq. (5)
        t += 1
        Convergence_curve[t - 1] = MRLeader_score
    time_elapsed = time.time() - start_time
    return MRLeader_score, Convergence_curve, MRLeader_pos, time_elapsed

def Bounds(s, lb, ub):
    # Apply the lower bound vector
    temp = np.array(s)
    I = temp < lb
    temp[I] = lb[I]
    # Apply the upper bound vector
    J = temp > ub
    temp[J] = ub[J]
    # Update this new move
    return temp