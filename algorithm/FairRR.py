import copy
import pandas as pd
from sklearn.utils import shuffle

class FairRR():
    """
    information [...]

    References:
        ...
    """
    def __init__(self,
                 df_dict,
                 classifier,
                 metric,
                 level,
                 remove):
        """
        Args:
        """
        self.df_dict = df_dict
        self.classifier = classifier
        self.metric = metric
        self.level = level
        self.remove = remove


    def fit(self, X_train, y_train):
        """
        Information

        Args:

        Returns:
        """
        def Find_Theta(t,p11,p10,p01,p00,fairness):
            if t >= 0:
                if fairness == 'DP':
                    theta11 = t / (p11 + p10 + t)
                    theta00 = t / (p01 + p00 + t)
                    theta10 = 0
                    theta01 = 0
                if fairness == 'EO':
                    theta11 = t / 2 / p11
                    theta00 = t / 2 / (p01 + t)
                    theta10 = 0
                    theta01 = 0
                if fairness == 'PE':
                    theta11 = t / 2 / (p10 + t)
                    theta00 = t / 2 / p00
                    theta10 = 0
                    theta01 = 0
            if t < 0:
                if fairness == 'DP':
                    theta11 = 0
                    theta00 = 0
                    theta10 = t / (t - p11 - p10)
                    theta01 = t / (t - p01 - p00)
                if fairness == 'EO':
                    theta11 = 0
                    theta00 = 0
                    theta10 = t / 2 / (t - p11)
                    theta01 = -1 * t / 2 / p01
                if fairness == 'PE':
                    theta11 = 0
                    theta00 = 0
                    theta10 = -1 * t / 2 / p10
                    theta01 = t / 2 / (t - p00)

            return theta11, theta10, theta01, theta00

        def test_all_parity(fairness, Y_test, Z_test, pred):
            if fairness == 'DP':
                parity = pred[Z_test == 1].mean() - pred[Z_test == 0].mean()
            elif fairness == 'EO':
                parity = pred[(Z_test == 1) & (Y_test == 1)].mean() - pred[(Z_test == 0) & (Y_test == 1)].mean()
            elif fairness == 'PE':
                parity = pred[(Z_test == 1) & (Y_test == 0)].mean() - pred[(Z_test == 0) & (Y_test == 0)].mean()

            return parity


        if self.metric in ("equalized_odds", "equal_opportunity"):
            fairness = "EO"
        elif self.metric in ("treatment_equality"):
            fairness = "PE"
        else:
            fairness = "DP"

        label = list(y_train.columns)[0]
        training_set = copy.deepcopy(X_train)
        training_set[label] = copy.deepcopy(y_train)

        Z_train = training_set[self.df_dict["sens_attrs"][0]]
        Y_train = training_set[label]
        X_train = training_set.drop(label, axis=1)

        training_set11 = training_set[(training_set[self.df_dict["sens_attrs"][0]] == 1) & (training_set[label] == 1)]
        training_set10 = training_set[(training_set[self.df_dict["sens_attrs"][0]] == 1) & (training_set[label] == 0)]
        training_set01 = training_set[(training_set[self.df_dict["sens_attrs"][0]] == 0) & (training_set[label] == 1)]
        training_set00 = training_set[(training_set[self.df_dict["sens_attrs"][0]] == 0) & (training_set[label] == 0)]

        n11 = len(training_set11)
        n10 = len(training_set10)
        n01 = len(training_set01)
        n00 = len(training_set00)
        n = len(training_set)
        p11 = n11 / n
        p10 = n10 / n
        p01 = n01 / n
        p00 = n00 / n
        
        training_set11_s = shuffle(training_set11)
        training_set10_s = shuffle(training_set10)
        training_set01_s = shuffle(training_set01)
        training_set00_s = shuffle(training_set00)

        if self.remove:
            for sens in self.df_dict["sens_attrs"]:
                X_train = X_train.drop(sens, axis=1)

        self.classifier.fit(X_train, Y_train)
        train_pred = self.classifier.predict(X_train)
        #disparity_val = acc_bias(self.dataset_train, np.asarray(train_pred).reshape(-1,1), self.unprivileged_groups, self.privileged_groups, self.metric, lam=0, no_abs=True)
        disparity_val = test_all_parity(fairness, Y_train.to_numpy(), Z_train.to_numpy(), train_pred)
        if abs(disparity_val) > self.level:
            if disparity_val > self.level:
                t_max = p11 + p10
                t_min = 0
                level0 = self.level
            else:
                t_max = 0
                t_min = -p01 - p00
                level0 = -1 * self.level
            t_mid = (t_max + t_min) / 2

            while abs(t_max - t_min) > 1e-4:
                X_train11 = training_set11_s.copy()
                X_train10 = training_set10_s.copy()
                X_train01 = training_set01_s.copy()
                X_train00 = training_set00_s.copy()

                theta = Find_Theta(t_mid,p11,p10,p01,p00,fairness)
                num_change11 =  int(n11 * theta[0])
                num_change10 =  int(n10 * theta[1])
                num_change01 =  int(n01 * theta[2])
                num_change00 =  int(n00 * theta[3])

                X_train11[label].values[:num_change11] = 0
                X_train10[label].values[:num_change10] = 1
                X_train01[label].values[:num_change01] = 0
                X_train00[label].values[:num_change00] = 1

                X_syn = pd.concat([X_train11,X_train10,X_train01,X_train00])
                Y_syn = X_syn[label]
                Z_syn = X_syn[self.df_dict["sens_attrs"][0]]
                X_syn = X_syn.drop(label,axis =1)

                if self.remove:
                    for sens in self.df_dict["sens_attrs"]:
                        X_syn = X_syn.drop(sens, axis=1)

                self.classifier.fit(X_syn, Y_syn)
                train_pred = self.classifier.predict(X_train)

                #disparity_val = acc_bias(self.dataset_train, np.asarray(train_pred).reshape(-1,1), self.unprivileged_groups, self.privileged_groups, self.metric, lam=0, no_abs=True)
                disparity_val = test_all_parity(fairness, Y_train.to_numpy(), Z_train.to_numpy(), train_pred)
                if disparity_val > level0:
                    t_min = t_min / 3 + 2 * t_mid / 3
                else:
                    t_max = t_max / 3 + 2 * t_mid / 3

                t_mid = (t_max + t_min) / 2 

        return self


    def predict(self, X_test):
        """
        Information

        Args:

        Returns:
        """
        pred = self.classifier.predict(X_test)

        return pred
        