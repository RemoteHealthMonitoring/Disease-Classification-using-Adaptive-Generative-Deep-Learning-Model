import time

import numpy as np


# -------- Levy flight generator (Eq.53) ----------
def levy_flight(beta=1.5, dim=1):
    sigma_u = (np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
               (np.math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1.0 / beta)
    u = np.random.normal(0, sigma_u, size=dim)
    v = np.random.normal(0, 1, size=dim)
    return u / (np.abs(v) ** (1.0 / beta))


# -------- Single RNBO function ----------
def NBOA(pop, obj_func, lb, ub, iters):
    Fm = 5
    H0 = 2.0
    e0 = 0.1
    Y = 0.5
    Nm = 1
    pop_size, dim = pop.shape[0], pop.shape[1]
    lb = np.ones(dim) * lb if np.isscalar(lb) else np.array(lb)
    ub = np.ones(dim) * ub if np.isscalar(ub) else np.array(ub)

    # Init population
    fitness = np.array([obj_func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    bestsol = pop[best_idx].copy()
    bestfit = fitness[best_idx]
    convergence = []

    def Fd(Fm, comp_d, comp_min, comp_max):
        denom = (comp_min - comp_max)
        arg = 0.0 if denom == 0 else (comp_d - comp_max) / denom * (np.pi / 2)
        return Fm * np.sin(arg)

    def H_of_M(H0, ch, dr):
        dr = max(dr, 1e-12)
        return H0 * np.exp(-ch / dr)
    ct = time.time()
    for it in range(1, iters + 1):
        # competence mapping
        if np.allclose(fitness, fitness[0]):
            comp = np.ones_like(fitness)
        else:
            normf = (fitness - np.min(fitness)) / (np.ptp(fitness) + 1e-12)
            comp = 1.0 - normf

        comp_min, comp_max = np.min(comp), np.max(comp)
        Fds = np.array([Fd(Fm, comp[d], comp_min, comp_max) for d in range(pop_size)])

        # update pop
        new_pop, new_fit = pop.copy(), fitness.copy()
        N_gravity = np.mean(pop, axis=0)
        ch = 1.0
        em = 2.0

        e = em - e0 * (1 - it / iters) * np.random.rand()

        for d in range(pop_size):
            Nd = pop[d]
            fd_int = max(1, min(int(abs(np.round(Fds[d]))), pop_size - 1))
            candidates = np.delete(np.arange(pop_size), d)
            chosen = np.random.choice(candidates, size=fd_int, replace=False)

            for r in chosen:
                Nr = pop[r]
                cdr = np.linalg.norm(Nd - Nr)
                H_M = H_of_M(H0, ch, cdr)
                J = 2.0 * pop_size / max(Nm, 1e-12)

                rand01 = np.random.rand()
                numerator = (2 * rand01 - 1) * J * Y * bestsol * (1 - H_M)
                levy = levy_flight(beta=1.5, dim=dim)
                term = (H_M * Nd + levy) * (1 + 2 * J * np.random.rand() - J)
                denom = 2 * J * np.random.rand() - J + H_M
                denom = denom if denom != 0 else 1e-12
                NE_r = (numerator + term) / denom

                NE_r = np.clip(NE_r, lb, ub)
                f_NE = obj_func(NE_r)
                if f_NE < new_fit[d]:
                    new_pop[d], new_fit[d] = NE_r, f_NE

            N_star = bestsol + 0.1 * np.random.randn(dim)
            levy = levy_flight(beta=1.5, dim=dim)
            trial = Nd + np.random.rand() * (N_star - N_gravity) + levy
            trial2 = Nd + np.random.rand() * (e * N_star - (1 - e) * N_gravity) + levy

            for cand in [trial, trial2]:
                cand = np.clip(cand, lb, ub)
                f_cand = obj_func(cand)
                if f_cand < new_fit[d]:
                    new_pop[d], new_fit[d] = cand, f_cand

        # Hunting/removal
        worst_count = max(1, int(0.1 * pop_size))
        worst_inds = np.argsort(new_fit)[-worst_count:]
        for idx in worst_inds:
            if np.random.rand() < 0.3:
                new_pop[idx] = np.random.uniform(lb, ub)
                new_fit[idx] = obj_func(new_pop[idx])

        pop, fitness = new_pop, new_fit
        cur_idx = np.argmin(fitness)
        if fitness[cur_idx] < bestfit:
            bestfit = fitness[cur_idx]
            bestsol = pop[cur_idx].copy()

        convergence.append(bestfit)

    ct = time.time() - ct
    return bestfit, convergence, bestsol, ct

