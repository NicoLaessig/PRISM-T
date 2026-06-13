from __future__ import annotations
import numpy as np
import pandas as pd


def _solve_ot_matrix(X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
    n0, n1 = X0.shape[0], X1.shape[0]
    diff = X0[:, np.newaxis, :] - X1[np.newaxis, :, :]
    C = np.sum(diff ** 2, axis=2)
    a = np.full(n0, 1.0 / n0)
    b = np.full(n1, 1.0 / n1)

    try:
        import ot
        return ot.emd(a, b, C)
    except ImportError:
        pass

    from scipy.optimize import linprog
    n_vars = n0 * n1
    A_eq_rows = np.zeros((n0, n_vars))
    for i in range(n0):
        A_eq_rows[i, i * n1:(i + 1) * n1] = 1.0
    A_eq_cols = np.zeros((n1, n_vars))
    for j in range(n1):
        A_eq_cols[j, j::n1] = 1.0
    A_eq = np.vstack([A_eq_rows, A_eq_cols])
    b_eq = np.concatenate([a, b])
    result = linprog(C.ravel(), A_eq=A_eq, b_eq=b_eq,
                     bounds=[(0, None)] * n_vars, method='highs')
    if not result.success:
        raise RuntimeError(f"OT LP solver failed: {result.message}")
    return result.x.reshape(n0, n1)


class FairWassersteinBarycenter:
    def __init__(
        self,
        df_dict,
        classifier,
        repair_mode="total_B",
        lam=1.0,
        random_state=0,
    ):
        if repair_mode not in {"total_A", "total_B", "geometric", "random"}:
            raise ValueError(f"Unknown repair_mode={repair_mode!r}")
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1]; got {lam}")
        self.sens_col = df_dict["sens_attrs"][0]
        self.classifier = classifier
        self.repair_mode = repair_mode
        self.lam = float(lam)
        self.random_state = random_state

    def fit(self, X_train: pd.DataFrame, y_train):
        X = X_train.copy()
        y = np.asarray(y_train).ravel()
        self._feat_cols = [c for c in X.columns if c != self.sens_col]
        s = X[self.sens_col].to_numpy()
        Xn = X[self._feat_cols].to_numpy().astype(float)

        idx_0 = np.where(s == 0)[0]
        idx_1 = np.where(s == 1)[0]
        X0 = Xn[idx_0]
        X1 = Xn[idx_1]
        n0, n1 = len(idx_0), len(idx_1)
        N = n0 + n1
        pi1 = n1 / N
        pi0 = n0 / N

        gamma = _solve_ot_matrix(X0, X1)

        if self.repair_mode == "total_A":
            x0_rep = pi0 * X0 + pi1 * n0 * (gamma @ X1)
            x1_rep = pi0 * n1 * (gamma.T @ X0) + pi1 * X1
            X_rep = Xn.copy()
            X_rep[idx_0] = x0_rep
            X_rep[idx_1] = x1_rep
            X_train_rep = pd.DataFrame(X_rep, columns=self._feat_cols)
            X_train_rep[self.sens_col] = s
            y_train_rep = y
            sw = None

        elif self.repair_mode == "geometric":
            lam = self.lam
            x0_rep = (1 - lam * pi1) * X0 + lam * pi1 * (n0 * (gamma @ X1))
            x1_rep = lam * pi0 * (n1 * (gamma.T @ X0)) + (1 - lam * pi0) * X1
            X_rep = Xn.copy()
            X_rep[idx_0] = x0_rep
            X_rep[idx_1] = x1_rep
            X_train_rep = pd.DataFrame(X_rep, columns=self._feat_cols)
            X_train_rep[self.sens_col] = s
            y_train_rep = y
            sw = None

        elif self.repair_mode == "total_B":
            ip = np.argwhere(gamma != 0)
            x_rep = pi0 * X0[ip[:, 0]] + pi1 * X1[ip[:, 1]]
            w = gamma[ip[:, 0], ip[:, 1]]

            y_src_0 = y[idx_0[ip[:, 0]]]
            y_src_1 = y[idx_1[ip[:, 1]]]

            X_full = np.vstack([x_rep, x_rep])
            y_full = np.concatenate([y_src_0, y_src_1])
            sens_full = np.concatenate([
                np.zeros(len(ip), dtype=int),
                np.ones(len(ip), dtype=int),
            ])
            sw = np.concatenate([w, w])
            sw = sw / sw.sum() * len(sw)

            X_train_rep = pd.DataFrame(X_full, columns=self._feat_cols)
            X_train_rep[self.sens_col] = sens_full
            y_train_rep = y_full

        elif self.repair_mode == "random":
            rng = np.random.default_rng(self.random_state)
            lam = self.lam
            B0 = rng.binomial(1, lam, size=n0)
            B1 = rng.binomial(1, lam, size=n1)
            ip = np.argwhere(gamma != 0)

            mask_0 = B0[ip[:, 0]] == 1
            ip_0 = ip[mask_0]
            x0_rep = pi0 * X0[ip_0[:, 0]] + pi1 * X1[ip_0[:, 1]]
            w_0 = gamma[ip_0[:, 0], ip_0[:, 1]] * n0
            y_0 = y[idx_0[ip_0[:, 0]]]

            x0_no = X0[B0 == 0]
            y0_no = y[idx_0[B0 == 0]]
            w0_no = np.ones(len(x0_no))

            mask_1 = B1[ip[:, 1]] == 1
            ip_1 = ip[mask_1]
            x1_rep = pi0 * X0[ip_1[:, 0]] + pi1 * X1[ip_1[:, 1]]
            w_1 = gamma[ip_1[:, 0], ip_1[:, 1]] * n1
            y_1 = y[idx_1[ip_1[:, 1]]]

            x1_no = X1[B1 == 0]
            y1_no = y[idx_1[B1 == 0]]
            w1_no = np.ones(len(x1_no))

            X_full = np.vstack([x0_no, x0_rep, x1_no, x1_rep])
            y_full = np.concatenate([y0_no, y_0, y1_no, y_1])
            sw = np.concatenate([w0_no, w_0, w1_no, w_1])
            sw = sw / sw.sum() * len(sw)
            sens_full = np.concatenate([
                np.zeros(len(x0_no) + len(x0_rep), dtype=int),
                np.ones(len(x1_no) + len(x1_rep), dtype=int),
            ])
            X_train_rep = pd.DataFrame(X_full, columns=self._feat_cols)
            X_train_rep[self.sens_col] = sens_full
            y_train_rep = y_full

        X_fit = X_train_rep[self._feat_cols]
        try:
            if sw is not None:
                self.classifier_ = self.classifier.fit(X_fit, y_train_rep,
                                                      sample_weight=sw)
            else:
                self.classifier_ = self.classifier.fit(X_fit, y_train_rep)
        except TypeError:
            self.classifier_ = self.classifier.fit(X_fit, y_train_rep)

        self.X_repaired_ = X_train_rep
        self.y_repaired_ = y_train_rep
        self.sample_weights_ = sw
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.classifier_.predict(X_test[self._feat_cols])

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.classifier_.predict_proba(X_test[self._feat_cols])