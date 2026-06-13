from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.linalg import sqrtm
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class PseudoBarycenter(BaseEstimator, ClassifierMixin):
    """
    information [...]

    References:
        ...
    """
    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        try:
            from sklearn.utils._tags import ClassifierTags
            tags.classifier_tags = ClassifierTags()
        except Exception:
            pass
        return tags

    def __init__(
        self,
        df_dict=None,
        classifier=None,
        repair_strength=1.0,
        transform_x=True,
        transform_y=True,
        drop_protected=False,
        ridge=1e-8,
        max_iter=1000,
        tol_x=1e-4,
        tol_y=1e-8,
        random_state=42,
    ):
        self.df_dict = df_dict
        self.classifier = classifier
        self.repair_strength = repair_strength
        self.transform_x = transform_x
        self.transform_y = transform_y
        self.drop_protected = drop_protected
        self.ridge = ridge
        self.max_iter = max_iter
        self.tol_x = tol_x
        self.tol_y = tol_y
        self.random_state = random_state

    @staticmethod
    def _to_numpy_y(y):
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError("y must have exactly one column.")
            return y.iloc[:, 0].to_numpy()
        if isinstance(y, pd.Series):
            return y.to_numpy()
        return np.asarray(y)

    @staticmethod
    def _real(A):
        A = np.asarray(A)
        if np.iscomplexobj(A):
            A = np.real(A)
        return A

    def _sqrtm_psd(self, A):
        A = np.asarray(A, dtype=float)
        A = 0.5 * (A + A.T)
        A = A + self.ridge * np.eye(A.shape[0])
        return self._real(sqrtm(A))

    def _invsqrtm_psd(self, A):
        return np.linalg.pinv(self._sqrtm_psd(A))

    def _cov(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[0] <= 1:
            return self.ridge * np.eye(X.shape[1])
        C = np.atleast_2d(np.cov(X.T))
        return C + self.ridge * np.eye(C.shape[0])

    @staticmethod
    def _mask(s, g):
        if isinstance(g, tuple):
            return np.array([row == g for row in s], dtype=bool)
        return s == g

    def _fit_x_barycenter_cov(self, covs, weights):
        d = covs[0].shape[0]
        rng = np.random.RandomState(self.random_state)
        B = rng.rand(d, d)
        B = 0.5 * (B + B.T) + d * np.eye(d)

        for _ in range(self.max_iter):
            B_sqrt = self._sqrtm_psd(B)
            B_new = np.zeros_like(B)
            for w, C in zip(weights, covs):
                B_new = B_new + w * self._sqrtm_psd(B_sqrt @ C @ B_sqrt)
            B_new = 0.5 * (B_new + B_new.T)
            if np.linalg.norm(B_new - B) < self.tol_x:
                B = B_new
                break
            B = B_new
        return B

    def _fit_x_maps(self, X, s):
        groups = self.groups_
        n = len(X)

        means, covs, weights = {}, {}, []
        for g in groups:
            Xg = X[self._mask(s, g)]
            means[g] = Xg.mean(axis=0)
            covs[g] = self._cov(Xg)
            weights.append(len(Xg) / n)

        bary_cov = self._fit_x_barycenter_cov(
            [covs[g] for g in groups], weights
        )
        global_mean = X.mean(axis=0)

        maps = {}
        for g in groups:
            Cg_sqrt = self._sqrtm_psd(covs[g])
            Cg_invsqrt = self._invsqrtm_psd(covs[g])
            T_g = Cg_invsqrt @ self._sqrtm_psd(Cg_sqrt @ bary_cov @ Cg_sqrt) @ Cg_invsqrt
            maps[g] = {
                "mean": means[g],
                "target_mean": global_mean,
                "T": self._real(T_g),
                "cov": covs[g],
            }

        self.x_bary_cov_ = bary_cov
        return maps

    def _apply_x_maps(self, X, s):
        X = np.asarray(X, dtype=float)
        X_new = X.copy()
        t = float(self.repair_strength)

        if not self.transform_x or t == 0.0:
            return X_new

        for g, info in self.x_maps_.items():
            mask = self._mask(s, g)
            if not np.any(mask):
                continue
            X_full = (X[mask] - info["mean"]) @ info["T"].T + info["target_mean"]
            X_new[mask] = (1.0 - t) * X[mask] + t * X_full
        return X_new

    def _fit_y_barycenter_var(self, yo_vars, weights):
        rng = np.random.RandomState(self.random_state)
        Y_bar = rng.rand()
        for _ in range(self.max_iter):
            Y_new = 0.0
            for w, v in zip(weights, yo_vars):
                Y_new += w * np.sqrt(np.sqrt(Y_bar) * v * np.sqrt(Y_bar))
            if abs(Y_bar - Y_new) < self.tol_y:
                Y_bar = Y_new
                break
            Y_bar = Y_new
        return float(Y_bar)

    def _fit_y_maps(self, X_fair, y, s):
        groups = self.groups_
        global_y_mean = float(np.mean(y))

        yo_vars, weights, group_means = [], [], {}
        per_group_aux = {}
        n = len(y)

        for g in groups:
            mask = self._mask(s, g)
            yg = y[mask].astype(float)
            Xg_fair = X_fair[mask]

            mean_g = float(np.mean(yg))
            group_means[g] = mean_g
            weights.append(len(yg) / n)

            joint = np.cov(yg, Xg_fair.T)         # shape (1+d, 1+d)
            yX_cov = joint[1:, 0]                 # length d
            X_cov = self._cov(Xg_fair)            # d x d, ridged

            yo_var = float(yX_cov @ np.linalg.pinv(X_cov) @ yX_cov.T)
            yo_var = max(yo_var, self.ridge)
            yo_vars.append(yo_var)
            per_group_aux[g] = yo_var

        Y_bar = self._fit_y_barycenter_var(yo_vars, weights)
        self.y_bar_ = Y_bar

        maps = {}
        for g in groups:
            yo_var = per_group_aux[g]
            sqrt_yo = np.sqrt(yo_var)
            inv_sqrt_yo = 1.0 / sqrt_yo
            T_Y = inv_sqrt_yo * np.sqrt(sqrt_yo * Y_bar * sqrt_yo) * inv_sqrt_yo
            maps[g] = {
                "mean": group_means[g],
                "target_mean": global_y_mean,
                "T": float(T_Y),
            }
        return maps

    def _apply_y_maps(self, y, s):
        y = np.asarray(y, dtype=float).ravel()
        y_new = y.copy()
        t = float(self.repair_strength)

        if not self.transform_y or t == 0.0:
            return y_new

        for g, info in self.y_maps_.items():
            mask = self._mask(s, g)
            if not np.any(mask):
                continue
            y_full = (y[mask] - info["mean"]) * info["T"] + info["target_mean"]
            y_new[mask] = (1.0 - t) * y[mask] + t * y_full
        return y_new

    def _binarize_y(self, y_cont):
        y_cont = np.asarray(y_cont, dtype=float).ravel()
        rng = np.random.RandomState(self.random_state)

        unique_vals = np.unique(y_cont)
        if unique_vals.size == 1:
            return (y_cont >= 0.5).astype(int)

        v_min, v_max = unique_vals.min(), unique_vals.max()
        probs = (unique_vals - v_min) / (v_max - v_min)

        y_out = np.empty_like(y_cont, dtype=int)
        for v, p in zip(unique_vals, probs):
            idx = np.where(y_cont == v)[0]
            y_out[idx] = rng.binomial(n=1, p=p, size=idx.size)
        return y_out

    def _joint_group_key(self, X_df):
        sens_cols = self.sens_cols_
        if len(sens_cols) == 1:
            return X_df[sens_cols[0]].to_numpy()
        # tuple-encode joint groups
        return pd.Series(
            list(zip(*[X_df[c].astype(object) for c in sens_cols])),
            index=X_df.index,
        ).to_numpy()

    def _protected_dummy_columns(self, columns):
        out = []
        for c in columns:
            for sc in self.sens_cols_:
                if c == sc or c.startswith(f"{sc}_"):
                    out.append(c)
                    break
        return out

    def fit(self, X_train, y_train):
        if self.df_dict is None or "sens_attrs" not in self.df_dict:
            raise ValueError("df_dict must be provided with key 'sens_attrs'.")
        if self.classifier is None:
            raise ValueError("A downstream `classifier` must be provided.")
        if not 0.0 <= float(self.repair_strength) <= 1.0:
            raise ValueError("repair_strength must be in [0, 1].")

        X_train = X_train.copy()
        y_arr = self._to_numpy_y(y_train).ravel()

        sens_cols = list(self.df_dict["sens_attrs"])
        for c in sens_cols:
            if c not in X_train.columns:
                raise ValueError(f"Sensitive attribute '{c}' not in X_train.")
        self.sens_cols_ = sens_cols
        self.feature_columns_ = list(X_train.columns)

        s_train = self._joint_group_key(X_train)
        self.groups_ = sorted(np.unique(s_train).tolist(), key=lambda g: str(g))

        X_num = pd.get_dummies(X_train, drop_first=False)
        X_num = X_num.astype(float)
        self.model_columns_ = list(X_num.columns)

        X_arr = X_num.to_numpy()

        self.x_maps_ = self._fit_x_maps(X_arr, s_train)
        X_fair = self._apply_x_maps(X_arr, s_train)

        if self.transform_y:
            self.y_maps_ = self._fit_y_maps(X_fair, y_arr, s_train)
            y_cont = self._apply_y_maps(y_arr, s_train)
            y_fit = self._binarize_y(y_cont)
        else:
            self.y_maps_ = None
            y_fit = y_arr.astype(int)

        X_fair_df = pd.DataFrame(
            X_fair, columns=self.model_columns_, index=X_train.index
        )
        X_fair_df = self._postprocess_representation(X_fair_df)

        self.train_columns_ = list(X_fair_df.columns)
        self.classifier_ = clone(self.classifier)
        self.classifier_.fit(X_fair_df, y_fit)
        self.classes_ = getattr(
            self.classifier_, "classes_", np.unique(y_fit)
        )
        return self

    def _postprocess_representation(self, X_fair_df):
        protected_cols = self._protected_dummy_columns(X_fair_df.columns)
        t = float(self.repair_strength)

        if self.drop_protected:
            return X_fair_df.drop(columns=protected_cols, errors="ignore")

        if self.transform_x and t > 0.0 and protected_cols:
            X_fair_df = X_fair_df.copy()
            X_fair_df[protected_cols] = X_fair_df[protected_cols].to_numpy() * (1.0 - t)
        return X_fair_df

    def _prepare_X(self, X):
        X = X.copy()
        for c in self.sens_cols_:
            if c not in X.columns:
                raise ValueError(f"Sensitive attribute '{c}' not in X.")

        s = self._joint_group_key(X)
        unseen = [g for g in np.unique(s) if g not in self.x_maps_]
        if unseen:
            pass

        X_num = pd.get_dummies(X, drop_first=False).astype(float)
        X_num = X_num.reindex(columns=self.model_columns_, fill_value=0.0)
        X_arr = X_num.to_numpy()

        X_fair = X_arr.copy()
        t = float(self.repair_strength)
        if self.transform_x and t > 0.0:
            for g, info in self.x_maps_.items():
                mask = self._mask(s, g)
                if not np.any(mask):
                    continue
                X_full = (X_arr[mask] - info["mean"]) @ info["T"].T + info["target_mean"]
                X_fair[mask] = (1.0 - t) * X_arr[mask] + t * X_full

        X_fair_df = pd.DataFrame(X_fair, columns=self.model_columns_, index=X.index)
        X_fair_df = self._postprocess_representation(X_fair_df)
        X_fair_df = X_fair_df.reindex(columns=self.train_columns_, fill_value=0.0)
        return X_fair_df

    def predict(self, X_test):
        return self.classifier_.predict(self._prepare_X(X_test))

    def predict_proba(self, X_test):
        Xf = self._prepare_X(X_test)
        if hasattr(self.classifier_, "predict_proba"):
            return self.classifier_.predict_proba(Xf)
        if hasattr(self.classifier_, "decision_function"):
            scores = self.classifier_.decision_function(Xf)
            probs = 1.0 / (1.0 + np.exp(-scores))
            return np.column_stack([1.0 - probs, probs])
        pred = self.classifier_.predict(Xf)
        return np.column_stack([1.0 - pred, pred])

    def transform(self, X):
        return self._prepare_X(X)