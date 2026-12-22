import pandas as pd
from numpy import matlib
from sklearn.utils import shuffle
from sklearn.impute import SimpleImputer
import random as rn
from GOA import GOA
from Glob_Vars import Glob_Vars
from MRA import MRA
from Model_AGenDRNN import Model_AGenDRNN
from Model_DNN import Model_DNN
from Model_GRU import Model_GRU
from Model_LSTM import Model_XGBoost_BiLSTM
from NBOA import NBOA
from Objective_Function import Objfun_Cls
from PROPOSED import PROPOSED
from Plot_Results import *
from PyCEA_DANet import PyCEA_DANet
from SGO import SGO

No_of_dataset = 4

# Read Dataset 1 (Breast)
an = 0
if an == 1:
    df = pd.read_csv('./Dataset/breast-cancer.csv')
    drop_data = df.drop(['diagnosis'], axis=1)
    Data = drop_data.values
    Tar = df.get(['diagnosis'])
    Target = np.asarray(Tar)
    # unique coden
    df = pd.DataFrame(Target)
    uniq = df[0].unique()
    Tar = np.asarray(df[0])
    target = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        target[index[0], uni] = 1
    Data, target = shuffle(Data, target)
    np.save('Data_1.npy', Data)
    np.save('Target_1.npy', target)

# Read Dataset 2 (Heart)
an = 0
if an == 1:
    df = pd.read_csv('./Dataset/heart.csv')
    data = df.values[:, : -1]
    Target = df.values[:, -1]

    np.save('Data_2.npy', data)
    np.save('Target_2.npy', Target)

# Read Dataset 3 (Hepatitis)
an = 0
if an == 1:
    df = pd.read_csv('./Dataset/hepatitis.csv')
    Data = df.values[:, : -1]
    Target = df.values[:, -1]

    # unique coden
    df = pd.DataFrame(Target)
    uniq = df[0].unique()
    Tar = np.asarray(df[0])
    target = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        target[index[0], uni] = 1
    Data, target = shuffle(Data, target)
    np.save('Data_3.npy', Data)
    np.save('Target_3.npy', target)

# Read Dataset 4 (Liver)
an = 0
if an == 1:
    df = pd.read_csv('./Dataset/indian_liver_patient.csv')
    data = df.values[:, : -1]
    Tars = df.values[:, -1]
    tar = np.zeros((data.shape[0], data.shape[1]))
    for i in range(data.shape[1]):
        if data[:, i][0] == str(data[:, i][0]):
            uniq = np.unique(data[:, i])
            Target = data[:, i]
            target = np.zeros((Target.shape[0]))  # create within rage zero values

            for uni in range(len(uniq)):
                index = np.where(Target == uniq[uni])
                target[index[0]] = uni + 1
            data[:, i] = target
    # unique coden
    df = pd.DataFrame(Tars)
    uniq = df[0].unique()
    Tar = np.asarray(df[0])
    targets = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        targets[index[0], uni] = 1
    data, targets = shuffle(data, targets)
    # Handle NaN values → replace with column mean
    imputer = SimpleImputer(strategy='mean')
    data = imputer.fit_transform(data)
    np.save('Data_4.npy', data)
    np.save('Target_4.npy', targets)

# Feature Fusion
an = 0
if an == 1:
    for s in range(No_of_dataset):
        Data = np.load('Data_' + str(s + 1) + '.npy', allow_pickle=True)
        Target = np.load('Target_' + str(s + 1) + '.npy', allow_pickle=True)
        Feat = PyCEA_DANet(Data, Target)
        np.save('Feature_' + str(s + 1) + '.npy', Feat)

# Optimization for Classification
an = 0
if an == 1:
    Sol = []
    fitness = []
    for n in range(No_of_dataset):
        Feat = np.load('Feature_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Feat 1
        Tar = np.load('Target_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Target
        Best_sol = []
        Target = Tar
        Glob_Vars.Feat = Feat
        Glob_Vars.Target = Target
        Npop = 10
        Chlen = 3  # Hidden Neuron Count,  Learning Rate,  Step per epoch in GenDRNN
        xmin = matlib.repmat(([5, 0.01, 100]), Npop, 1)
        xmax = matlib.repmat(([255, 0.99, 500]), Npop, 1)
        initsol = np.zeros(xmin.shape)
        for i in range(xmin.shape[0]):
            for j in range(xmin.shape[1]):
                initsol[i, j] = rn.uniform(xmin[i, j], xmax[i, j])
        fname = Objfun_Cls
        max_iter = 50

        print('GOA....')
        [bestfit1, fitness1, bestsol1, Time1] = GOA(initsol, fname, xmin, xmax, max_iter)  # GOA

        print('NBOA....')
        [bestfit2, fitness2, bestsol2, Time2] = NBOA(initsol, fname, xmin, xmax, max_iter)  # NBOA

        print('MRA....')
        [bestfit3, fitness3, bestsol3, Time3] = MRA(initsol, fname, xmin, xmax, max_iter)  # MRA

        print('SGO....')
        [bestfit4, fitness4, bestsol4, Time4] = SGO(initsol, fname, xmin, xmax, max_iter)  # SGO

        print('PROPOSED....')
        [bestfit5, fitness5, bestsol5, Time5] = PROPOSED(initsol, fname, xmin, xmax, max_iter)  # Proposed

        Sol.append([bestsol1, bestsol2, bestsol3, bestsol4, bestsol5])
        fitness.append([fitness1, fitness2, fitness3, fitness4, fitness5])

    np.save('BestSol.npy', Sol)
    np.save('Fitness.npy', fitness)

# Classification
an = 0
if an == 1:
    EV = []
    for n in range(No_of_dataset):
        Feat = np.load('Feature_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Feat 1
        Tar = np.load('Target_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Target
        sol = np.load('BEST_Sol.npy', allow_pickle=True)[n][4, :]
        Eval = []
        Activation_Function = ['Linear', 'Relu', 'Tanh', 'Sigmoid', 'Softmax']
        for m in range(len(Activation_Function)):
            per = round(Feat.shape[0] * 0.75)
            EVAL = np.zeros((10, 25))
            train_data = Feat[:per, :]
            train_target = Tar[:per, :]
            test_data = Feat[per:, :]
            test_target = Tar[per:, :]
            for i in range(5):  # for all algorithms
                EVAL[i, :], pred4 = Model_AGenDRNN(train_data, train_target, test_data, test_target, m, sol[i].astype('int'))
            EVAL[5, :] = Model_DNN(train_data, train_target, test_data, test_target, m)
            EVAL[6, :] = Model_GRU(train_data, train_target, test_data, test_target, m)
            EVAL[7, :] = Model_XGBoost_BiLSTM(train_data, train_target, test_data, test_target, m)
            EVAL[8, :] = Model_AGenDRNN(train_data, train_target, test_data, test_target, m)
            EVAL[9, :] = EVAL[4, :]
            Eval.append(EVAL)
        EV.append(Eval)
    np.save('Eval_All_Act.npy', EV)

plot_results_conv()
ROC_curve()
Plot_Confusion()
Plot_Results()
Plot_table()
Plot_Results_obj()