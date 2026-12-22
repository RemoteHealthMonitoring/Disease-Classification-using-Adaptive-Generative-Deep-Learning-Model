from itertools import cycle
import numpy as np
from matplotlib import pyplot as plt
from prettytable import PrettyTable
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix

No_of_Dataset = 4


def plot_results_conv():
    for k in range(No_of_Dataset):
        conv = np.load('Fitness.npy', allow_pickle=True)[k]

        Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
        Algorithm = ['GOA-GDRNN', 'NBOA-GDRNN', 'MRA-GDRNN', 'SGO-GDRNN', 'MDGSGO-GDRNN']
        color = ['green', 'cyan', 'deeppink', 'green', 'k']
        markerfacecolor = ['red', 'green', 'cyan', 'y', 'black']
        Value = np.zeros((conv.shape[0], 5))
        for j in range(conv.shape[0]):
            Value[j, 0] = np.min(conv[j, :])
            Value[j, 1] = np.max(conv[j, :])
            Value[j, 2] = np.mean(conv[j, :])
            Value[j, 3] = np.median(conv[j, :])
            Value[j, 4] = np.std(conv[j, :])

        Table = PrettyTable()
        Table.add_column("Statistical", Statistics)
        for j in range(len(Algorithm)):
            Table.add_column(Algorithm[j], Value[j, :])
        print('------------------------------------- Statistical Analysis -------------------------------------------')
        print(Table)

        fig = plt.figure()
        fig.canvas.manager.set_window_title('Convergence')
        iteration = np.arange(conv.shape[1])
        for m in range(conv.shape[0]):
            plt.plot(iteration, conv[m, :], color=color[m], linewidth=3, marker='h',
                     markerfacecolor=markerfacecolor[m], markersize=8, label=Algorithm[m])
        plt.xlabel('Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        path = "./Results/Conv_%s.png" % (str(k + 1))
        plt.savefig(path)
        plt.show(block=False)
        plt.pause(1)
        plt.close()


def ROC_curve():
    for k in range(No_of_Dataset):
        lw = 2
        cls = ['DNN', 'GRU', 'XGBoost-BiLSTM', ' GDRNN', 'MDGSGO-GDRNN']
        # Create a figure and axis
        fig, ax = plt.subplots()
        fig.canvas.manager.set_window_title('Roc Curve')
        Actual = np.load('Target_' + str(k + 1) + '.npy', allow_pickle=True).astype('int')
        per = round(Actual.shape[0] * 0.75)
        Actual = Actual[per:, :]
        colors = cycle(["#fe2f4a", "#8b88f8", "#fc824a", "lime", "black"])
        for i, color in zip(range(len(cls)), colors):
            Predicted = np.load('Y_Score_' + str(k + 1) + '.npy', allow_pickle=True)[i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label=cls[i],
            )
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontweight='bold')
        plt.ylabel("True Positive Rate", fontweight='bold')
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path = "./Results/ROC_%s.png" % (str(k + 1))
        plt.savefig(path)
        plt.show(block=False)
        plt.pause(1)
        plt.close()


def Plot_Confusion():
    Terms = [['Malignant', 'Benign'], ['Normal', 'Defect'], ['No', 'Yes'], ['Non Liver Patient', 'Liver Patient']]
    for n in range(No_of_Dataset):
        Actual = np.load('Actual.npy', allow_pickle=True)[n]
        Predict = np.load('Predict.npy', allow_pickle=True)[n]

        fig = plt.figure()
        ax = fig.add_axes([0.15, 0.17, 0.8, 0.8])

        cm = confusion_matrix(np.asarray(Actual).argmax(axis=1), np.asarray(Predict).argmax(axis=1))

        # Change colormap to 'coolwarm', 'Blues', 'viridis', or any other suitable map
        sns.heatmap(cm, annot=True, fmt='g', cmap="coolwarm", ax=ax)

        ax.xaxis.set_ticklabels(Terms[n])
        ax.yaxis.set_ticklabels(Terms[n])

        plt.ylabel('Actual')
        plt.xlabel('Predicted')

        path = "./Results/Confusion_%s.png" % (str(n + 1))
        plt.savefig(path, dpi=300)  # Increase resolution
        plt.show(block=False)
        plt.pause(2)
        plt.close()


def Plot_table():
    for l in range(No_of_Dataset):
        Eval = np.load('Eval_ALL_Kfold.npy', allow_pickle=True)[l]
        Graph_Term = np.array([0]).astype(int)
        Comparison = ['Algorithm', 'Classifier']
        Networks = [['Kfold', 'GOA-GDRNN', 'NBOA-GDRNN', 'MRA-GDRNN', 'SGO-GDRNN', 'MDGSGO-GDRNN'],
                    ['Kfold', 'DNN', 'GRU', 'XGBoost-BiLSTM', ' GDRNN', 'MDGSGO-GDRNN']]
        variation = ['1', '2', '3', '4', '5']
        value = Eval[:, :, 4:]
        for m in range(len(Comparison)):
            Table = PrettyTable()
            Table.add_column(Networks[m][0], variation)
            for j in range(len(Networks[m]) - 1):
                if m == 1:  # for Network
                    k = len(Networks[m]) + j - 1
                else:
                    k = j
                Table.add_column(Networks[m][j + 1],
                                 [item for sublist in value[:, k, Graph_Term] for item in sublist])
            print(
                '------------------------- Dataset - ' + str(l + 1) + ' Kfold  -' +
                Comparison[m] + ' - Comparison - Accuracy  -------------------------------')
            print(Table)


def Plot_Results():
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 score', 'MCC',
             'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']
    Graph_Term = [0, 1, 2, 3, 8, 7, 5, 6, 9]  # Metrics to plot
    for l in range(No_of_Dataset):
        Eval = np.load('Eval_All_Act.npy', allow_pickle=True)[l]

        # Data
        ALG = ['GOA-GDRNN', 'NBOA-GDRNN', 'MRA-GDRNN', 'SGO-GDRNN', 'MDGSGO-GDRNN']
        Colors_ALG = ['#31C7E9', '#5FC785', 'indigo', '#FBAA47', 'Deeppink']

        cls = ['DNN', 'GRU', 'XGBoost-BiLSTM', ' GDRNN', 'MDGSGO-GDRNN']
        colors_cls = ['lightcoral', 'darkviolet', 'teal', 'hotpink', 'blue']
        for m in range(len(Graph_Term)):
            Graph = Eval[:, :, Graph_Term[m] + 4]

            bar_width = 0.15
            plt.figure(figsize=(8, 6))

            x = np.arange(Graph.shape[0])  # x-axis for bars

            # Plot first graph (Algorithms)
            for i in range(Graph.shape[0]):
                plt.bar(x + i * bar_width, Graph[:, i], width=bar_width, label=ALG[i], color=Colors_ALG[i])

            plt.xticks(x + bar_width * 2, ['Linear', 'ReLU', 'Tanh', 'Sigmoid', 'Softmax'], fontsize=10)
            plt.xlabel('Activation Function', fontsize=12)
            plt.ylabel(Terms[Graph_Term[m]], fontsize=12)

            # Legend
            dot_markers = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10) for color
                           in
                           Colors_ALG]
            plt.legend(dot_markers, ALG, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=10, frameon=False,
                       ncol=len(ALG))

            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            plt.tight_layout()
            path = f"./Results/Dataset_{l + 1}_Act_Alg_{Terms[Graph_Term[m]]}.png"
            plt.savefig(path, bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()

            # Plot second graph (Networks)
            plt.figure(figsize=(8, 6))

            x = np.arange(Graph.shape[0])  # Keep x the same for consistency

            for i in range(5, Graph.shape[1]):
                plt.bar(x + (i - 5) * bar_width, Graph[:, i], width=bar_width, label=cls[i - 5],
                        color=colors_cls[i - 5])

            plt.xticks(x + bar_width * 2, ['Linear', 'ReLU', 'Tanh', 'Sigmoid', 'Softmax'],
                       fontsize=10)  # Same xticks as first graph
            plt.xlabel('Activation Function', fontsize=12)
            plt.ylabel(Terms[Graph_Term[m]], fontsize=12)

            # Legend
            dot_markers = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10) for color
                           in
                           colors_cls]
            plt.legend(dot_markers, cls, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=10, frameon=False,
                       ncol=len(cls))

            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            plt.tight_layout()
            path = f"./Results/Dataset_{l + 1}_Act_method_{Terms[Graph_Term[m]]}.png"
            plt.savefig(path, bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()


def Plot_Results_obj():
    for l in range(No_of_Dataset):
        Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 score', 'MCC',
                 'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']
        Graph_Term = [0, 3, 7]

        Eval = np.load('Eval_All_Kfold.npy', allow_pickle=True)[l]

        for m in range(len(Graph_Term)):
            Graph = Eval[:, :, Graph_Term[m] + 4]

            variation = ["1", "2", "3", "4", "5"]
            y_base = np.arange(len(variation)) * 2.5
            bar_height = 0.6
            bar_offset = 0.35
            colors = ['mediumseagreen', 'mediumpurple', 'indianred', 'mediumseagreen', 'indianred']

            plt.figure(figsize=(10, 6))
            plt.barh(y_base + bar_offset, Graph[:, 1], height=bar_height, color=colors, label='DRNN')
            plt.barh(y_base - bar_offset, Graph[:, 4], height=bar_height, color='gray', label='MDGSGO-GDRNN')

            for i in range(len(variation)):
                # Text at the starting point of each bar (left edge)
                plt.text(0.01, y_base[i] + bar_offset,
                         f"{Graph[:, 1][i]:.2f}", va='center', ha='left', fontsize=10, fontweight='bold', color='white')

                plt.text(0.01, y_base[i] - bar_offset,
                         f"{Graph[:, 4][i]:.2f}", va='center', ha='left', fontsize=9, fontweight='bold', color='black')

            plt.yticks(y_base, variation)
            plt.xlabel(Terms[Graph_Term[m]])
            plt.ylabel('Kfold')
            plt.grid(axis='x', linestyle='-', alpha=0.5)

            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)

            # Remove border lines (spines)
            ax = plt.gca()
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['bottom'].set_visible(False)

            plt.tight_layout()
            path = f"./Results/Dataset_{l + 1}_Act_{Terms[Graph_Term[m]]}.png"
            plt.savefig(path, bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()


if __name__ == '__main__':
    plot_results_conv()
    ROC_curve()
    Plot_Confusion()
    Plot_Results()
    Plot_table()
    Plot_Results_obj()
