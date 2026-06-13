import numpy as np
import pandas as pd

from typing import Any, Dict, Optional, List, Tuple

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier


def _as_numpy_1d(y):
    if isinstance(y, (pd.Series, pd.DataFrame)):
        return np.asarray(y).ravel()
    return np.asarray(y).ravel()

def _safe_drop(df, cols):
    cols = [c for c in cols if c in df.columns]
    return df.drop(cols, axis=1) if cols else df

def _get_sens_col(df_dict):
    if "sens_attrs" not in df_dict or not df_dict["sens_attrs"]:
        raise ValueError('df_dict must include non-empty key "sens_attrs".')
    return df_dict["sens_attrs"][0]

def _is_binary_y(y):
    u = np.unique(y)
    return u.size <= 2 and set(u).issubset({0, 1})

def _rng(seed):
    return np.random.default_rng(seed)

def _require_column(X, col):
    if col not in X.columns:
        raise ValueError(f"Column '{col}' not found in X.")

def _ensure_numeric(df, where):
    bad = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(
            f"{where}: requires numeric features. Non-numeric columns: {bad}. "
            f"Please encode (e.g., one-hot) before using this method."
        )

def _infer_adv_dis_values(s, adv_val=None):
    uniq = np.unique(s)
    if uniq.size != 2:
        raise ValueError("This implementation expects a binary sensitive attribute (two unique values).")
    if adv_val is None:
        adv_val = np.max(uniq)
    dis_val = uniq[0] if uniq[1] == adv_val else uniq[1]
    return adv_val, dis_val


class _BaseWrapper:
    def __init__(self,
            df_dict,
            classifier,
            remove=True
        ):
        self.df_dict = df_dict
        self.classifier = classifier
        self.remove = remove

        self.sens_col = _get_sens_col(df_dict)

        self.classifier_ = None
        self._train_columns_ = None

        self.y_train_relab_ = None
        self.flip_indices_ = None

    def _fit_classifier(self, X_train, y_train, sample_weight=None):
        X_train = X_train.copy()
        if self.remove:
            X_fit = _safe_drop(X_train, [self.sens_col])
        else:
            X_fit = X_train
        self._train_columns_ = list(X_fit.columns)

        self.classifier_ = clone(self.classifier)
        if sample_weight is not None:
            try:
                self.classifier_.fit(X_fit, y_train, sample_weight=sample_weight)
            except TypeError:
                int_weights = np.maximum(np.round(sample_weight).astype(int), 0)
                indices = []
                for i, w in enumerate(int_weights):
                    indices.extend([i] * w)
                if len(indices) == 0:
                    indices = list(range(len(y_train)))
                indices = np.array(indices)
                self.classifier_.fit(X_fit.iloc[indices], y_train[indices])
        else:
            self.classifier_.fit(X_fit, y_train)

    def predict(self, X_test):
        if self.classifier_ is None:
            raise RuntimeError("Call fit() before predict().")

        X_test = X_test.copy()
        if self.remove:
            X_pred = _safe_drop(X_test, [self.sens_col])
        else:
            X_pred = X_test

        missing = [c for c in self._train_columns_ if c not in X_pred.columns]
        if missing:
            raise ValueError(f"X_test missing columns seen during training: {missing}")

        X_pred = X_pred[self._train_columns_]
        return self.classifier_.predict(X_pred)


class Massaging(_BaseWrapper):
    """
    Massaging from Kamiran & Calders (2009).
    """
    def __init__(self,
            df_dict,
            classifier,
            remove=True,
            random_state=0,
            ranker=None,
            sens_value_advantaged=None
        ):
        self.random_state = random_state
        self.ranker = ranker
        self.sens_value_advantaged = sens_value_advantaged
        super().__init__(df_dict, classifier, remove=remove)

    def fit(self, X_train, y_train):
        X = X_train.copy()
        y = _as_numpy_1d(y_train)
        if not _is_binary_y(y):
            raise ValueError("Massaging expects binary labels {0,1}.")
        _require_column(X, self.sens_col)

        s = X[self.sens_col].to_numpy()
        adv_val, dis_val = _infer_adv_dis_values(s, self.sens_value_advantaged)

        X_rank = _safe_drop(X, [self.sens_col])
        r = clone(self.ranker) if self.ranker is not None else LogisticRegression(max_iter=1000, solver="lbfgs")
        r.fit(X_rank, y)
        if not hasattr(r, "predict_proba"):
            raise ValueError("Ranker must support predict_proba.")
        scores = r.predict_proba(X_rank)[:, 1]

        m_adv = (s == adv_val)
        m_dis = (s == dis_val)

        n_adv = int(m_adv.sum())  # |s_bar|
        n_dis = int(m_dis.sum())  # |s|

        if n_adv == 0 or n_dis == 0:
            self.y_train_relab_ = y.copy()
            self.flip_indices_ = np.array([], dtype=int)
            self._fit_classifier(X, y)
            return self

        # Number of modifications M according to the paper formula
        pos_dis = int(y[m_dis].sum())     # |s AND +|
        pos_adv = int(y[m_adv].sum())     # |s_bar AND +|

        M_num = (n_dis * pos_adv) - (n_adv * pos_dis)
        M_denom = n_adv + n_dis
        M = int(np.round(M_num / M_denom))

        # In case that the disadvantaged group is already at least as favored
        if M <= 0:
            self.y_train_relab_ = y.copy()
            self.flip_indices_ = np.array([], dtype=int)
            self._fit_classifier(X, y)
            return self

        # Promotion candidates: disadvantaged negatives, descending by score
        dis_neg_idx = np.where(m_dis & (y == 0))[0]
        dis_neg_sorted = dis_neg_idx[np.argsort(-scores[dis_neg_idx])]

        # Demotion candidates: advantaged positives, ascending by score
        adv_pos_idx = np.where(m_adv & (y == 1))[0]
        adv_pos_sorted = adv_pos_idx[np.argsort(scores[adv_pos_idx])]

        n_flips = min(M, dis_neg_sorted.size, adv_pos_sorted.size)

        flip_up = dis_neg_sorted[:n_flips]
        flip_down = adv_pos_sorted[:n_flips]

        y_new = y.copy()
        y_new[flip_up] = 1
        y_new[flip_down] = 0

        flips = np.concatenate([flip_up, flip_down])

        self.y_train_relab_ = y_new
        self.flip_indices_ = flips
        self._fit_classifier(X, y_new)
        return self



class FairWASP(_BaseWrapper):
    """
    FairWASP from Xiong et al. (2024).
    """
    def __init__(self,
            df_dict,
            classifier,
            remove=True,
            epsilon=0.1,
            cost_type="sqeuclidean",
            max_iter=500,
            tol=1e-6,
            random_state=0,
            sens_value_advantaged=None
        ):
        self.epsilon = epsilon
        self.cost_type = cost_type
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.sens_value_advantaged = sens_value_advantaged
        super().__init__(df_dict, classifier, remove=remove)
 
    def _build_cost_matrix(self, Z):
        diff = Z[:, np.newaxis, :] - Z[np.newaxis, :, :]
        if self.cost_type == "sqeuclidean":
            C = np.sum(diff ** 2, axis=2)
        elif self.cost_type == "euclidean":
            C = np.sqrt(np.sum(diff ** 2, axis=2))
        else:
            raise ValueError(f"Unknown cost_type: {self.cost_type}")
        return C
 
    def _build_fairness_constraints(self, d, y, epsilon):
        n = len(d)
        unique_d = np.unique(d)
        unique_y = np.unique(y)
 
        p_Y = {}
        for yv in unique_y:
            p_Y[yv] = np.sum(y == yv) / n
 
        rows = []
        for dv in unique_d:
            for yv in unique_y:
                mask_dy = ((d == dv) & (y == yv)).astype(float)
                mask_d = (d == dv).astype(float)
 
                # Upper bound
                row_upper = (1 + epsilon) * p_Y[yv] * mask_d - mask_dy
                rows.append(row_upper)
 
                # Lower bound
                row_lower = mask_dy - (1.0 / (1 + epsilon)) * p_Y[yv] * mask_d
                rows.append(row_lower)
 
        return np.array(rows)
 
    def _solve_dual(self, C, A, n):
        m = A.shape[0]
 
        lam = np.zeros(m)
        best_obj = np.inf
        best_theta = np.ones(n)
 
        step_size_0 = 1.0
 
        for iteration in range(self.max_iter):
            At_lam = A.T @ lam
            C_bar = At_lam[np.newaxis, :] - C
 
            j_star = np.argmax(C_bar, axis=1)
            F_val = sum(C_bar[i, j_star[i]] for i in range(n))
 
            # Recover theta from the row-wise argmax
            theta = np.zeros(n)
            for i in range(n):
                theta[j_star[i]] += 1
 
            constraint_vals = A @ theta
            feasible = np.all(constraint_vals >= -1e-8)
 
            if feasible and F_val < best_obj:
                best_obj = F_val
                best_theta = theta.copy()
 
            subgrad = np.array([sum(A[k, j_star[i]] for i in range(n))
                                for k in range(m)])
 
            step = step_size_0 / (1 + iteration * 0.1)
 
            lam = lam - step * subgrad
            lam = np.maximum(lam, 0)
 
            if iteration > 10:
                grad_norm = np.linalg.norm(subgrad)
                if grad_norm < self.tol * n:
                    break

        assert abs(best_theta.sum() - n) < 1e-6, \
            f"θ sum = {best_theta.sum()}, expected {n}"
 
        return best_theta.astype(int)
 
    def fit(self, X_train, y_train):
        X = X_train.copy()
        y = _as_numpy_1d(y_train)
        _require_column(X, self.sens_col)
 
        s = X[self.sens_col].to_numpy()
        n = len(y)
 
        X_feat = _safe_drop(X, [self.sens_col])
        _ensure_numeric(X_feat, "FairWASP")
        X_np = X_feat.to_numpy().astype(float)
 
        X_std = X_np.std(axis=0)
        X_std[X_std < 1e-10] = 1.0
        X_norm = X_np / X_std
 
        y_col = y.astype(float).reshape(-1, 1)
        y_std = max(y_col.std(), 1e-10)
        y_norm = y_col / y_std
        Z = np.hstack([X_norm, y_norm])
 
        C = self._build_cost_matrix(Z)
 
        A = self._build_fairness_constraints(s, y, self.epsilon)
 
        # In case that the original data already satisfies the constraints
        theta_uniform = np.ones(n)
        if np.all(A @ theta_uniform >= -1e-8):
            self.weights_ = theta_uniform.astype(int)
            self.y_train_relab_ = y.copy()
            self.flip_indices_ = np.array([], dtype=int)
            self._fit_classifier(X, y)
            return self
 
        theta = self._solve_dual(C, A, n)
 
        # Duplicate/remove samples according to the weights
        indices = []
        for i in range(n):
            w = int(theta[i])
            indices.extend([i] * w)
 
        if len(indices) == 0:
            indices = list(range(n))
 
        indices = np.array(indices)
 
        X_reweighted = X.iloc[indices].reset_index(drop=True)
        y_reweighted = y[indices]
 
        self.weights_ = theta
        self.reweighted_indices_ = indices
        self.y_train_relab_ = y_reweighted
        self.flip_indices_ = np.array([], dtype=int)
 
        self._fit_classifier(X_reweighted, y_reweighted)
        return self



class FRoC(_BaseWrapper):
    """
    FRoC Sun et al. (2022).
    """
    def __init__(self,
            df_dict,
            classifier,
            remove=True,
            random_state=0,
            surrogate=None,
            sens_value_advantaged=None,
            delta_F=0.05,
            delta_R=0.50,
            max_iters=1000,
            k=0.003,
            epsilon_adv=0.3
        ):
        self.random_state = random_state
        self.surrogate = surrogate
        self.sens_value_advantaged = sens_value_advantaged
        self.delta_F = delta_F
        self.delta_R = delta_R
        self.max_iters = max_iters
        self.k = k
        self.epsilon_adv = epsilon_adv
        super().__init__(df_dict, classifier, remove=remove)

    @staticmethod
    def _disparity(y_pred, s, adv_val, dis_val):
        m_dis = (s == dis_val)
        m_adv = (s == adv_val)
        if m_dis.sum() == 0 or m_adv.sum() == 0:
            return 0.0
        return abs(float(y_pred[m_dis].mean()) - float(y_pred[m_adv].mean()))

    @staticmethod
    def _fgsm(model, X, y, epsilon):
        if not hasattr(model, "coef_"):
            return X + epsilon * np.sign(np.random.randn(*X.shape))
        w = model.coef_.flatten()
        logits = X @ w + model.intercept_[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
        residuals = (probs - y)
        grad_per_sample = residuals[:, np.newaxis] * w[np.newaxis, :]
        return X + epsilon * np.sign(grad_per_sample)

    def fit(self, X_train, y_train):
        X0 = X_train.copy()
        y0 = _as_numpy_1d(y_train)
        if not _is_binary_y(y0):
            raise ValueError("FRoC expects binary labels {0,1}.")
        _require_column(X0, self.sens_col)

        s0 = X0[self.sens_col].to_numpy()
        adv_val, dis_val = _infer_adv_dis_values(s0, self.sens_value_advantaged)

        X_feat = _safe_drop(X0, [self.sens_col])
        _ensure_numeric(X_feat, "FRoC")
        X_arr = X_feat.to_numpy().astype(float)

        n_orig = len(y0)
        d = X_arr.shape[1]

        # Number of samples to flip per iteration (fraction or absolute)
        if isinstance(self.k, float) and self.k < 1.0:
            k_count = max(1, int(np.ceil(n_orig * self.k)))
        else:
            k_count = int(self.k)

        # Coefficient vector for the disparity loss
        m_dis = (s0 == dis_val)
        m_adv = (s0 == adv_val)
        n_dis = max(m_dis.sum(), 1)
        n_adv = max(m_adv.sum(), 1)
        c_vec = np.zeros(n_orig)
        c_vec[m_dis] = 1.0 / n_dis
        c_vec[m_adv] = -1.0 / n_adv

        y_cur = y0.copy()
        y_orig = y0.copy()
        X_cur = X_arr.copy()
        s_cur = s0.copy()

        chosen_F = []
        chosen_R = []
        X_adv_all = None

        rng = _rng(self.random_state)

        for iteration in range(int(self.max_iters)):
            # Training data: original (with flipped labels) + adversarial augmentation
            if X_adv_all is not None:
                X_train_it = np.vstack([X_arr, X_adv_all])
                y_train_it = np.concatenate([y_cur, y_cur[chosen_R]])
            else:
                X_train_it = X_arr.copy()
                y_train_it = y_cur.copy()

            surr = clone(self.surrogate) if self.surrogate is not None else LogisticRegression(max_iter=1000, solver="lbfgs")
            surr.fit(X_train_it, y_train_it)

            if hasattr(surr, "coef_"):
                theta_vec = np.concatenate([surr.coef_.flatten(), surr.intercept_])
                n_train = X_train_it.shape[0]
                X_aug = np.hstack([X_train_it, np.ones((n_train, 1))])
                logits = X_aug @ theta_vec
                probs_all = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
                w_diag = probs_all * (1 - probs_all) + 1e-10
                H = (X_aug.T * w_diag[np.newaxis, :]) @ X_aug / n_train
                H += 1e-6 * np.eye(H.shape[0])
                H_inv = np.linalg.inv(H)
            else:
                H_inv = None

            if H_inv is not None:
                X_orig_aug = np.hstack([X_arr, np.ones((n_orig, 1))])
                logits_orig = X_orig_aug @ theta_vec
                probs_orig = 1.0 / (1.0 + np.exp(-np.clip(logits_orig, -500, 500)))
                grad_utility = ((probs_orig - y_orig)[:, np.newaxis] * X_orig_aug).mean(axis=0)
            else:
                grad_utility = None

            # Convergence check
            y_pred_probs = probs_orig if H_inv is not None else surr.predict_proba(X_arr)[:, 1]
            y_pred_binary = (y_pred_probs >= 0.5).astype(float)
            disp = self._disparity(y_pred_binary, s0, adv_val, dis_val)

            X_adv_check = self._fgsm(surr, X_arr, y_cur, self.epsilon_adv)
            y_pred_adv = surr.predict(X_adv_check)
            rob_acc = float((y_pred_adv == y_orig).mean())

            if rob_acc >= self.delta_R and disp <= self.delta_F:
                break

            # Fairness step: label flipping
            if disp > self.delta_F and H_inv is not None and len(chosen_F) < n_orig:
                I_theta = []
                for i in range(n_orig):
                    grad_orig_i = (probs_orig[i] - y_cur[i]) * X_orig_aug[i]
                    grad_flip_i = (probs_orig[i] - (1 - y_cur[i])) * X_orig_aug[i]
                    grad_diff = grad_flip_i - grad_orig_i
                    I_theta.append(-H_inv @ grad_diff)

                disp_val = np.sum(c_vec * probs_orig)
                w_orig = probs_orig * (1 - probs_orig)
                grad_fairness = 2.0 * disp_val * (c_vec * w_orig)[:, np.newaxis] * X_orig_aug
                grad_fairness = grad_fairness.sum(axis=0)

                infl_F = np.full(n_orig, -1.0)
                for i in range(n_orig):
                    I_F = np.dot(grad_fairness, I_theta[i])
                    I_U = np.dot(grad_utility, I_theta[i])
                    infl_F[i] = I_F * np.exp(-abs(I_U))

                indices = np.argsort(infl_F)
                chosen_F_set = set(chosen_F)
                actual_indices = []
                for item in indices:
                    if infl_F[item] >= 0:
                        break
                    if item not in chosen_F_set:
                        actual_indices.append(item)
                        if len(actual_indices) == k_count:
                            break

                chosen_F.extend(actual_indices)
                for item in actual_indices:
                    y_cur[item] = 1.0 - y_cur[item]

            # Robustness step: adversarial augmentation
            if rob_acc < self.delta_R and H_inv is not None and len(chosen_R) < n_orig:
                X_adv = self._fgsm(surr, X_arr, y_cur, self.epsilon_adv)

                # Per-sample robustness influence
                X_adv_aug = np.hstack([X_adv, np.ones((n_orig, 1))])
                logits_adv = X_adv_aug @ theta_vec
                probs_adv = 1.0 / (1.0 + np.exp(-np.clip(logits_adv, -500, 500)))

                I_theta_R = []
                for i in range(n_orig):
                    grad_rob_i = (probs_adv[i] - y_cur[i]) * X_adv_aug[i]
                    I_theta_R.append(-H_inv @ grad_rob_i)

                # Robustness gradient
                grad_robustness = ((probs_adv - y_orig)[:, np.newaxis] * X_adv_aug).mean(axis=0)

                infl_R = np.full(n_orig, -1.0)
                for i in range(n_orig):
                    I_rob = np.dot(grad_robustness, I_theta_R[i])
                    I_U = np.dot(grad_utility, I_theta_R[i])
                    infl_R[i] = I_rob * np.exp(-abs(I_U))

                # Select the k samples with the most negative influence
                indices = np.argsort(infl_R)
                chosen_R_set = set(chosen_R)
                actual_indices = []
                for item in indices:
                    if infl_R[item] >= 0:
                        break
                    if item not in chosen_R_set:
                        actual_indices.append(item)
                        if len(actual_indices) == k_count:
                            break

                chosen_R.extend(actual_indices)
                new_adv = X_adv[actual_indices]
                if X_adv_all is None:
                    X_adv_all = new_adv.copy()
                else:
                    X_adv_all = np.vstack([X_adv_all, new_adv])

        # Build final training DataFrame
        if X_adv_all is not None:
            extra_X = X_adv_all
            extra_y = y_cur[chosen_R]
            extra_s = s0[chosen_R]
            df_extra = pd.DataFrame(extra_X, columns=X_feat.columns)
            df_extra[self.sens_col] = extra_s
            X_final = pd.concat([X0, df_extra], axis=0).reset_index(drop=True)
            y_final = np.concatenate([y_cur, extra_y])
        else:
            X_final = X0.copy()
            y_final = y_cur.copy()

        self.y_train_relab_ = y_final
        self.flip_indices_ = np.array(chosen_F, dtype=int)
        self._fit_classifier(X_final, y_final)
        return self
