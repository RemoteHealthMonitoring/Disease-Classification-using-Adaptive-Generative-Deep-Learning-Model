import numpy as np
import time


def PROPOSED(X, obj_fn, lb, ub, max_eval):
    start_time = time.time()
    convergence = []  # fitness history storage

    pop_size, dim = X.shape[0], X.shape[1]
    seed = 42
    max_evals = max_eval
    verbose = True
    tol: float = 1e-12

    if pop_size % 2 != 0:
        raise ValueError("pop_size must be even.")

    m = pop_size // 2
    rng = np.random.default_rng(seed)

    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    if lb.shape == ():
        lb = np.full(dim, float(lb))
    if ub.shape == ():
        ub = np.full(dim, float(ub))

    def clip(x):
        return np.minimum(np.maximum(x, lb), ub)

    # Initial population
    X = lb + rng.random((pop_size, dim)) * (ub - lb)

    evals = 0
    F = np.empty(pop_size, dtype=float)
    for i in range(pop_size):
        F[i] = float(obj_fn(X[i]))
        evals += 1

    # Best solution
    best_idx = int(np.argmin(F))
    best_x = X[best_idx].copy()
    best_f = float(F[best_idx])
    prev_best = best_f

    convergence.append(best_f)

    while evals < max_evals:

        perm = rng.permutation(pop_size)
        Xsh = X[perm]
        Fsh = F[perm]

        Off = Xsh[:m].copy()
        Def = Xsh[m:].copy()

        DG = np.mean(Def, axis=0)
        OG = np.mean(Off, axis=0)

        Off_new1 = Off.copy()
        WorstFit = np.max(F)

        # PROPOSED Update
        for i in range(m):
            r2 = rng.random()
            r3 = rng.integers(0, m)

            CurrentFit = Fsh[i]
            denom = CurrentFit + WorstFit
            fit_ratio = CurrentFit / denom if denom != 0 else 0

            Off_new1[i] = Off[i] + fit_ratio * DG - r2 * Def[r3]
            Off_new1[i] = clip(Off_new1[i])

        # Duel stage
        SOG_list = []
        SDG_list = []
        for i in range(m):
            r3 = rng.integers(0, m)
            off_pos = Off_new1[i]
            def_pos = Def[r3]

            f_off = float(obj_fn(off_pos))
            evals += 1
            f_def = float(obj_fn(def_pos))
            evals += 1

            if f_off < f_def:
                SOG_list.append(off_pos.copy())
            else:
                SDG_list.append(def_pos.copy())

        SOG = np.vstack(SOG_list) if len(SOG_list) > 0 else np.zeros((0, dim))
        SDG = np.vstack(SDG_list) if len(SDG_list) > 0 else np.zeros((0, dim))

        # SOG update
        Off_new2 = Off_new1.copy()
        if SOG.shape[0] > 0:
            SOG_mean = np.mean(SOG, axis=0)
            BS = best_x.copy()
            for i in range(m):
                r1 = rng.random()
                r2 = rng.random()
                Off_new2[i] = Off_new1[i] + r1 * SOG_mean - r2 * BS
                Off_new2[i] = clip(Off_new2[i])

        # Defensive update
        Def_new1 = Def.copy()
        for i in range(m):
            r1 = rng.random()
            r2 = rng.random()
            r3 = rng.integers(0, m)
            Def_new1[i] = Def[i] + r1 * OG - r2 * Off[r3]
            Def_new1[i] = clip(Def_new1[i])

        # Rebuild population
        updated_sh = np.vstack([Off_new2, Def_new1])
        updated_f_sh = np.empty(pop_size, dtype=float)

        for i in range(pop_size):
            updated_f_sh[i] = float(obj_fn(updated_sh[i]))
            evals += 1

        # Restore ordering
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(pop_size)
        X = updated_sh[inv_perm]
        F = updated_f_sh[inv_perm]

        # Bridge-pass
        if SOG.shape[0] > 0 and SDG.shape[0] > 0:
            for s in SOG:
                r1 = rng.random()
                r2 = rng.random()
                k = rng.integers(0, SDG.shape[0])
                X3 = s + r1 * best_x - r2 * SDG[k]
                X3 = clip(X3)

                f3 = float(obj_fn(X3))
                evals += 1
                if f3 < best_f:
                    best_f = f3
                    best_x = X3.copy()

        # Update global best
        current_best_idx = int(np.argmin(F))
        current_best_f = float(F[current_best_idx])

        if current_best_f < best_f:
            best_f = current_best_f
            best_x = X[current_best_idx].copy()

        convergence.append(best_f)

        # Stopping tolerance
        if abs(prev_best - best_f) <= tol:
            if verbose:
                print(f"Stopped: tolerance reached, evals={evals}, best_f={best_f}")
            break

        prev_best = best_f

    runtime = time.time() - start_time
    return best_f, convergence, best_x, runtime
