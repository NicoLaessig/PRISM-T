import pandas as pd
from aif360.algorithms.inprocessing import ExponentiatedGradientReduction
from aif360.datasets import BinaryLabelDataset, RegressionDataset
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
#from catboost import CatBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier


class AIF_ExponentiatedGradientReduction():
    """
    information [...]

    References:
        ...
    """
    def __init__(self,
                 df_dict,
                 classifier,
                 metric,
                 eps,
                 learning_rate,
                 nu,
                 remove,
                 reg):
        """
        Args:
        """
        self.df_dict = df_dict
        if classifier == "LogisticRegression":
            self.classifier = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=100)
        elif classifier == "RandomForest":
            self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        elif classifier == "GradientBoosting":
            self.classifier = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        elif classifier == "XGBoost":
            self.classifier = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", random_state=42, n_jobs=4)
        elif classifier == "DecisionTree":
            self.classifier = DecisionTreeClassifier()
        elif classifier == "MLP":
            self.classifier = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500, early_stopping=True, random_state=42)
        elif classifier == "LGBM":
            self.classifier = LGBMClassifier(n_estimators=200, max_depth=-1, num_leaves=31, learning_rate=0.05,
                subsample=0.8, objective="binary", random_state=42, n_jobs=4)
        #elif classifier == "CatBoost":
         #   self.classifier = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05,
          #      verbose=0, random_state=42, thread_count=4)
        else:
            self.classifier = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=100)
        if metric == "demographic_parity":
            self.metric = "DemographicParity"
        elif metric in ("equalized_odds", "equal_opportunity"):
            self.metric = "EqualizedOdds"
        else:
            self.metric = "DemographicParity"
        self.eps = eps
        self.lr = learning_rate
        self.nu = None if nu == "None" else nu
        self.remove = remove
        self.reg =reg


    def fit(self, X_train, y_train):
        """
        Information

        Args:

        Returns:
        """
        drop_prot_attr = bool(self.remove)

        train_df = pd.merge(X_train, y_train, left_index=True, right_index=True)
        if isinstance(self.df_dict["favored"], int) or isinstance(self.df_dict["favored"], float):
            favored = self.df_dict["favored"]
        else:
            favored = self.df_dict["favored"][0]
        if self.reg:
            dataset_train = RegressionDataset(df=train_df, dep_var_name=[self.df_dict["label"]], protected_attribute_names=self.df_dict["sens_attrs"], privileged_classes=[favored])
        else:
            dataset_train = BinaryLabelDataset(df=train_df, label_names=[self.df_dict["label"]], protected_attribute_names=self.df_dict["sens_attrs"])
        self.model = ExponentiatedGradientReduction(self.classifier, self.metric, eps=self.eps, eta0=self.lr, nu=self.nu, drop_prot_attr=drop_prot_attr)
        self.model.fit(dataset_train)

        return self


    def predict(self, X_test):
        """
        Information

        Args:

        Returns:
        """
        #test_df = pd.merge(X_test, y_test, left_index=True, right_index=True)
        X_test[self.df_dict["label"]] = 0
        dataset_test = BinaryLabelDataset(df=X_test, label_names=[self.df_dict["label"]], protected_attribute_names=self.df_dict["sens_attrs"])
        pred = list(self.model.predict(dataset_test).labels.ravel())

        return pred
    

    def predict_estimators(self, X_test):
        """
        Information

        Args:

        Returns:
        """
        #test_df = pd.merge(X_test, y_test, left_index=True, right_index=True)
        #X_test[self.df_dict["label"]] = 0
        #dataset_test = BinaryLabelDataset(df=X_test, label_names=[self.df_dict["label"]], protected_attribute_names=self.df_dict["sens_attrs"])

        classifier_list = self.model.model.model_.predictors_
        pred_list = []
        for classifier in classifier_list:
            pred_list.append(classifier.predict(X_test))

        return pred_list
        