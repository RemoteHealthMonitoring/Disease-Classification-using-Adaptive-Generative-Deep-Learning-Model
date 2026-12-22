import numpy as np
from Glob_Vars import Glob_Vars
from Model_AGenDRNN import Model_AGenDRNN


def Objfun_Cls(Soln):
    Feat = Glob_Vars.Feat
    Target = Glob_Vars.Target
    if Soln.ndim == 2:
        v = Soln.shape[0]
        Fitn = np.zeros((Soln.shape[0], 1))
    else:
        v = 1
        Fitn = np.zeros((1, 1))
    for i in range(v):
        soln = np.array(Soln)

        if soln.ndim == 2:
            sol = Soln[i]
        else:
            sol = Soln
        steps = 15
        learnper = round(Feat.shape[0] * 0.80)
        train_data = Feat[learnper:, :]
        train_target = Target[learnper:, :]
        test_data = Feat[:learnper, :]
        test_target = Target[:learnper, :]
        Eval = Model_AGenDRNN(train_data, train_target, test_data, test_target, steps, sol.astype('int'))
        Fitn[i] = (1 / (Eval[4] + Eval[7])) + Eval[14]  # (1 / (Accuracy + Precision)) + FOR
    return Fitn
