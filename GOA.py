import time

import numpy as np
from scipy.special import erf, erfinv
import math


def levy_flight(beta, dim):
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    step = u / np.abs(v) ** (1 / beta)
    return 0.01 * step


def penalty_function(x, func, constraints, penalty_coef=1e6):
    fx = func(x)
    penalty = 0.0
    for g in constraints:
        val = g(x)
        penalty += penalty_coef * max(0, val) ** 2
    return fx + penalty


def sample_from_PV(mu, sigma, lb, ub):
    r = np.random.rand(len(mu))
    y = np.sqrt(2) * sigma * erfinv(
        -erf((mu + 1) / (np.sqrt(2) * sigma))
        - r * erf((mu - 1) / (np.sqrt(2) * sigma))
        + r * erf((mu + 1) / (np.sqrt(2) * sigma))
    ) + mu
    y = np.clip(y, -1, 1)
    return 0.5 * y * (ub - lb) + 0.5 * (ub + lb)


def update_PV(mu, sigma, winner, loser, Ntotal):
    mu_new = mu + (winner - loser) / Ntotal
    temp = sigma ** 2 + mu ** 2 - mu_new ** 2 + (winner ** 2 - loser ** 2) / Ntotal
    sigma_new = np.sqrt(np.maximum(temp, 1e-12))
    return mu_new, sigma_new


def GOA(Np, func, lb, ub, Kmax):
    dim = len(lb)   # dimension from bounds

    # Default groups
    groups = 5
    group_size = Np // groups

    # Initialize PV parameters
    mu = [np.zeros(dim) for _ in range(groups)]
    sigma = [np.ones(dim) * 10 for _ in range(groups)]

    # Bounds convert to numpy
    lb = np.array(lb)
    ub = np.array(ub)

    # Elite initialization
    elite = []
    elite_fit = []
    for g in range(groups):
        sol = sample_from_PV(mu[g], sigma[g], lb, ub)
        fit = func(sol)
        elite.append(sol)
        elite_fit.append(fit)

    gbest = elite[np.argmin(elite_fit)]
    gbest_fit = min(elite_fit)

    convergence_curve = []
    ct = time.time()

    for t in range(Kmax):
        for g in range(groups):
            x = sample_from_PV(mu[g], sigma[g], lb, ub)
            tt = 1 - (t / Kmax)

            # Exploration / Exploitation
            if np.random.rand() >= 0.5:
                # Exploration
                if np.random.rand() >= 0.5:
                    # U-shaped dive
                    au = 2 * np.cos(2 * np.pi * np.random.rand()) * tt
                    u1 = np.random.uniform(-au, au, dim)
                    A = (2 * np.random.rand() - 1) * au
                    rand_group = np.random.randint(groups)
                    u2 = A * (x - sample_from_PV(mu[rand_group], sigma[rand_group], lb, ub))
                    xnew = x + u1 + u2
                else:
                    # V-shaped dive
                    bv = 2 * np.sign(np.random.rand() - 0.5) * tt
                    v1 = np.random.uniform(-bv, bv, dim)
                    B = (2 * np.random.rand() - 1) * bv
                    mean_sol = np.mean(elite, axis=0)
                    v2 = B * (x - mean_sol)
                    xnew = x + v1 + v2
            else:
                # Exploitation
                M = 2.5
                v_speed = 1.5
                L = 0.2 + (2 - 0.2) * np.random.rand()
                R = M * v_speed ** 2 / L
                t2 = 1 + (t / Kmax)
                capturability = 1 / (R * t2)

                if capturability >= 0.2:
                    Delt = capturability * np.abs(x - gbest)
                    xnew = x + tt * Delt * (x - gbest)
                else:
                    Lv = levy_flight(1.5, dim)
                    xnew = gbest - (x - gbest) * tt * Lv

            xnew = np.clip(xnew, lb, ub)
            fit_new = func(xnew)

            # Update elite
            if fit_new < elite_fit[g]:
                winner, loser = xnew, elite[g]
                elite[g], elite_fit[g] = xnew, fit_new
            else:
                winner, loser = elite[g], xnew

            mu[g], sigma[g] = update_PV(mu[g], sigma[g], winner, loser, Np)

        # Communication
        for _ in range(groups):
            if np.random.rand() > 0.5:
                g1, g2 = np.random.choice(groups, 2, replace=False)
                if elite_fit[g1] < elite_fit[g2]:
                    elite[g2], elite_fit[g2] = elite[g1], elite_fit[g1]
            else:
                g1 = np.random.randint(groups)
                g2 = np.argmin(elite_fit)
                if elite_fit[g2] < elite_fit[g1]:
                    elite[g1], elite_fit[g1] = elite[g2], elite_fit[g2]

        min_idx = np.argmin(elite_fit)
        if elite_fit[min_idx] < gbest_fit:
            gbest, gbest_fit = elite[min_idx], elite_fit[min_idx]

        convergence_curve.append(gbest_fit)

    ct = time.time() - ct
    return gbest_fit, convergence_curve, gbest, ct

