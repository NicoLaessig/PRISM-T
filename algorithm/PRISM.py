import copy
import numpy as np
import pandas as pd
import ot
import time
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
import xgboost as xgb


class PRISM:

    def __init__(self, df_dict, metric='demographic_parity', uc_strategy='high_uc',
                 lam=0.0, gamma=0.0, reg=0.02, threshold=0.5, val_size=0.2,
                 prevalence_alpha=0.5, clip_eps=1e-06, use_feature_cost=True,
                 reference_subsample='auto', reference_strat="adjusted:uncertainty",
                 proba_output=False, k_best=0.1, random_state=42,
                 alpha=0.0, alpha_pre=0.0, source_ot="adjusted",
                 surrogate="XGB",
                 teacher_n_estimators=200, student_params=None,
                 no_preprocess=False, drop_sensitive=False):
        self.sensitive = df_dict['sens_attrs']
        self.label = df_dict['label']
        self.df_dict = df_dict

        self.metric = str(metric).lower().strip()
        if self.metric in {'dp'}:
            self.metric = 'demographic_parity'
        if self.metric in {'eod', 'eo'}:
            self.metric = 'equalized_odds'
        if self.metric not in {'demographic_parity', 'equalized_odds'}:
            raise ValueError("metric must be 'demographic_parity' or 'equalized_odds'.")

        self.uc_strategy = uc_strategy
        self.lam = lam
        self.gamma = gamma
        self.reg = float(reg)
        self.total_start = time.time()

        if isinstance(threshold, str):
            if threshold.strip().lower() != 'auto':
                raise ValueError(
                    "threshold must be a float or the string 'auto'."
                )
            self.threshold = 'auto'
        else:
            self.threshold = float(threshold)

        self.val_size = float(val_size)
        self.prevalence_alpha = float(prevalence_alpha)
        self.clip_eps = float(clip_eps)
        self.use_feature_cost = bool(use_feature_cost)

        if reference_subsample == 'auto':
            self.reference_subsample = -1
        else:
            self.reference_subsample = int(reference_subsample)

        self.reference_strat = reference_strat
        self.proba_output = proba_output
        self.k_best = float(k_best)
        self.random_state = int(random_state)
        self.drop_sensitive = bool(drop_sensitive)
        self.no_preprocess = bool(no_preprocess)
        self.alpha = float(alpha)
        self.alpha_pre = float(alpha_pre)

        self.source_ot = source_ot

        self.teacher = RandomForestClassifier(
            n_estimators=int(teacher_n_estimators),
            random_state=self.random_state,
        )
        if surrogate == "GBR":
            self.student = GradientBoostingRegressor(
                random_state=self.random_state, **(student_params or {})
            )
        else:
            self.student = xgb.XGBRegressor(
                n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=self.random_state
            )

        self._sens_col = None
        self._ref_probs = None
        self._ref_feats = None
        self.threshold_ = None
        self.unc_val_ = 1.0


    def _get_sensitive_col(self):
        sens = self.sensitive
        if isinstance(sens, (list, tuple)):
            if len(sens) == 1:
                return sens[0]
            return '_sens_composite_'
        return sens

    @staticmethod
    def _build_composite_column(df, sens_cols):
        parts = [df[c].astype(str) for c in sens_cols]
        return parts[0].str.cat(parts[1:], sep='__')

    def _ensure_composite_sensitive(self, X):
        sens = self.sensitive
        if isinstance(sens, (list, tuple)) and len(sens) > 1:
            comp_col = '_sens_composite_'
            if comp_col not in X.columns:
                X[comp_col] = self._build_composite_column(X, sens)
            return comp_col
        if isinstance(sens, (list, tuple)):
            return sens[0]
        return sens

    def _student_X(self, X):
        if not self.drop_sensitive:
            if '_sens_composite_' in X.columns:
                return X.drop(columns=['_sens_composite_'])
            return X
        sens = self.sensitive
        drop_cols = []
        if isinstance(sens, (list, tuple)):
            drop_cols.extend(sens)
        else:
            drop_cols.append(sens)
        if '_sens_composite_' in X.columns:
            drop_cols.append('_sens_composite_')
        drop_cols = [c for c in drop_cols if c in X.columns]
        return X.drop(columns=drop_cols) if drop_cols else X


    @staticmethod
    def _entropy(p, eps=1e-12):
        p = np.clip(p, eps, 1.0 - eps)
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    @staticmethod
    def _as_float_or_best(x):
        if isinstance(x, str):
            return x
        return float(x)

    def _resolve_subsample_size(self, n):
        if self.reference_subsample <= 0 or self.reference_subsample >= n:
            return max(1, 10 * int(np.sqrt(n)))
        return int(self.reference_subsample)


    def _stratified_reference(self, X_train, p_train, p_raw, unc):
        """Build a reference set by binning on p and stratified sampling."""
        rng = np.random.RandomState(self.random_state)
        n = len(X_train)
        if n == 0:
            return np.array([], dtype=float), None

        target_n = min(self._resolve_subsample_size(n), n)
        df = pd.DataFrame({'p': np.asarray(p_train, float),
                           'p_r': np.asarray(p_raw, float),
                           'u': np.asarray(unc, float)})
        num_bins = max(10, int(np.sqrt(n)))
        if "adjusted" in self.reference_strat:
            df['bin'] = pd.cut(df['p'], bins=num_bins, labels=False, duplicates='drop')
        elif "raw" in self.reference_strat:
            df['bin'] = pd.cut(df['p_r'], bins=num_bins, labels=False, duplicates='drop')
        frac = min(target_n / n, 1.0)

        if "uncertainty" in self.reference_strat:
            def sample_low_uncertainty(x):
                k = int(np.ceil(frac * len(x)))
                k = max(1, min(k, len(x)))

                u = np.asarray(x["u"], float)

                if np.allclose(u.max(), u.min()):
                    return x.sample(n=k, random_state=self.random_state)

                u_norm = (u - u.min()) / (u.max() - u.min() + 1e-12)

                weights = 1.0 - u_norm
                weights = np.maximum(weights, 1e-12)
                weights = weights / weights.sum()

                return x.sample(n=k, weights=weights, random_state=self.random_state)

            sampled = (
                df.dropna(subset=["bin"])
                .groupby("bin", group_keys=False)
                .apply(sample_low_uncertainty)
            )

            if len(sampled) > target_n:
                u = np.asarray(sampled["u"], float)
                if np.allclose(u.max(), u.min()):
                    sampled = sampled.sample(n=target_n, random_state=self.random_state)
                else:
                    u_norm = (u - u.min()) / (u.max() - u.min() + 1e-12)
                    weights = 1.0 - u_norm
                    weights = np.maximum(weights, 1e-12)
                    weights = weights / weights.sum()
                    sampled = sampled.sample(
                        n=target_n,
                        weights=weights,
                        random_state=self.random_state
                    )

            pos_idx = sampled.index.to_numpy()

            if len(pos_idx) == 0:
                pos_idx = rng.choice(np.arange(n), size=target_n, replace=False)

        elif "classic" in self.reference_strat:
            sampled = df.groupby('bin', group_keys=False).apply(
                lambda x: x.sample(frac=frac, random_state=self.random_state)
            )
            pos_idx = sampled.index.to_numpy()
            if len(pos_idx) == 0:
                pos_idx = rng.choice(np.arange(n), size=min(target_n, n), replace=False)


        ref_probs = np.asarray(p_train, float)[pos_idx]
        ref_feats = X_train.iloc[pos_idx].to_numpy() if self.use_feature_cost else None
        ref_unc = np.asarray(unc, float)[pos_idx]
        
        return ref_probs, ref_feats, ref_unc


    def _sinkhorn_to_ref(self, p_src, X_src, unc_src, ref_probs, ref_feats, ref_unc):
        p_src = np.clip(np.asarray(p_src, float), self.clip_eps, 1 - self.clip_eps)
        q = np.clip(np.asarray(ref_probs, float), self.clip_eps, 1 - self.clip_eps)
        if len(q) == 0 or len(p_src) == 0:
            return p_src

        ns, nt = len(p_src), len(q)
        a = np.ones(ns) / ns
        b = np.ones(nt) / nt

        # probability cost
        C2 = cdist(p_src.reshape(-1, 1), q.reshape(-1, 1), metric='sqeuclidean')
        C2n = C2 / C2.max() if C2.max() > 0 else C2.copy()

        # feature cost (optional)
        Dn = None
        if self.use_feature_cost and X_src is not None and ref_feats is not None:
            D = cdist(np.asarray(X_src, float), np.asarray(ref_feats, float),
                      metric='cosine')
            Dn = D / D.max() if D.max() > 0 else D.copy()

        # uncertainty cost (optional)
        u_src = np.asarray(unc_src, float)
        u_ref = np.asarray(ref_unc, float)
        u_all = np.concatenate([u_src, u_ref])
        u_min, u_max = u_all.min(), u_all.max()
        if u_all.max() > u_all.min():
            u_src = (u_src - u_min.min()) / (u_max - u_min + 1e-12)
            u_ref = (u_ref - u_min.min()) / (u_max - u_min + 1e-12)
        else:
            u_src = np.zeros_like(u_src)
            u_ref = np.zeros_like(u_ref)
        U = np.abs(u_src[:, None] - u_ref[None, :])

        # auto-tune lam / gamma if requested; left out in our paper version
        lam = self._as_float_or_best(self.lam)
        gamma = self._as_float_or_best(self.gamma)
        median_C2 = float(np.median(C2n))
        k = self.k_best

        if lam == 'best':
            lam_val = 0.0 if Dn is None else k * (median_C2 / (float(np.median(Dn)) + 1e-08))
        else:
            lam_val = float(lam)

        if gamma == 'best':
            IQR_U = float(np.percentile(U, 75) - np.percentile(U, 25))
            gamma_val = k * (median_C2 / (IQR_U + 1e-08))
        else:
            gamma_val = float(gamma)

        # build cost matrix
        M = C2n.copy()
        if Dn is not None and lam_val != 0.0:
            M = M + lam_val * Dn

        uc_active = gamma_val != 0.0 and self.uc_strategy != 'old_no_uc'
        if uc_active:
            if self.uc_strategy == 'old_high_uc':
                M = M + gamma_val * (1.0 - U)
            elif self.uc_strategy == 'old_low_uc':
                M = M + gamma_val * U
            elif self.uc_strategy == 'old_mid_uc':
                mid = u_src * (1.0 - u_src) * 2.0
                if mid.max() > 0:
                    mid = mid / mid.max()
                UM = np.tile(mid[:, None], (1, nt))
                M = M + gamma_val * UM
            elif self.uc_strategy == 'new_pairwise_uc':
                M = M + gamma_val * U
            elif self.uc_strategy == 'new_high_uc':
                move_penalty = 1.0 + gamma_val * (1.0 - u_src[:, None])
                M = M * move_penalty
            elif self.uc_strategy == 'new_low_uc':
                move_penalty = 1.0 + gamma_val * u_src[:, None]
                M = M * move_penalty
            else:
                raise ValueError(
                    "uc_strategy must be 'high_uc', 'low_uc', 'mid_uc', or 'no_uc'."
                )

        if M.max() > 0:
            M = M / M.max()

        # entropic regularizer: scale by the mean uncertainty if the UC term is active
        reg = self.reg * self.unc_val_ if uc_active else self.reg

        Pi = ot.sinkhorn(a, b, M, reg)
        row_sums = Pi.sum(axis=1)
        p_tilde = np.where(row_sums > 0, Pi @ q / row_sums, p_src)
        return np.clip(p_tilde, self.clip_eps, 1 - self.clip_eps)


    def _preprocess_ot(self, X_train, y_train):
        start = time.time()
        self._sens_col = self._ensure_composite_sensitive(X_train)
        self.teacher.fit(X_train, y_train)
        y_arr = (y_train.values if isinstance(y_train, (pd.Series, pd.DataFrame))
                 else np.asarray(y_train))
        y_arr = np.asarray(y_arr).astype(int).ravel()
        p_raw = self.teacher.predict_proba(X_train)[:, 1]

        if self.no_preprocess:
            return p_raw

        p_raw = np.clip(p_raw, self.clip_eps, 1 - self.clip_eps)

        unc = self._entropy(p_raw)

        if self.alpha_pre == -1:
            return y_train.values
        
        p_train = (1 - self.alpha_pre) * p_raw + self.alpha_pre * y_train.values
        self.unc_val_ = float(np.mean(unc))

        s_vals = X_train[self._sens_col].to_numpy()
        p_tilde = np.empty_like(p_train, dtype=float)
        start = time.time()

        if self.metric == 'demographic_parity':
            # one global reference, transport each sensitive group toward it
            ref_probs, ref_feats, ref_unc = self._stratified_reference(X_train, p_train, p_raw, unc)
            self._ref_probs, self._ref_feats, self._ref_unc = ref_probs, ref_feats, ref_unc
            start = time.time()

            for g in np.unique(s_vals):
                mask = s_vals == g
                if mask.sum() < 2:
                    p_tilde[mask] = p_train[mask]
                    continue
                if self.source_ot == "adjusted":
                    p_src = p_train[mask]
                elif self.source_ot == "raw":
                    p_src = p_raw[mask]
                X_src = (X_train.loc[mask].to_numpy()
                         if self.use_feature_cost and ref_feats is not None else None)
                unc_src = unc[mask]
                p_tilde[mask] = self._sinkhorn_to_ref(
                    p_src, X_src, unc_src, ref_probs, ref_feats, ref_unc
                )
            start = time.time()

        else:  # equalized_odds; attention: this is NOT used in PRISM-T and part to fix for future versions.
            # per-class reference (pooled across groups within the class),
            # transport each sensitive group toward its class reference
            for cls_value in (0, 1):
                m_cls = y_arr == cls_value
                if m_cls.sum() < 2:
                    p_tilde[m_cls] = p_train[m_cls]
                    continue

                X_cls = X_train.loc[m_cls]
                p_cls = p_train[m_cls]
                unc_cls = unc[m_cls]

                ref_probs, ref_feats, ref_unc = self._stratified_reference(
                    X_cls, p_cls, p_raw[m_cls], unc_cls
                )
                if len(ref_probs) < 2:
                    p_tilde[m_cls] = p_train[m_cls]
                    continue

                for g in np.unique(s_vals):
                    m = m_cls & (s_vals == g)
                    if m.sum() < 2:
                        p_tilde[m] = p_train[m]
                        continue
                    p_src = p_train[m]
                    unc_src = unc[m]
                    X_src = (X_train.loc[m].to_numpy()
                             if self.use_feature_cost and ref_feats is not None else None)
                    p_tilde[m] = self._sinkhorn_to_ref(
                        p_src, X_src, unc_src, ref_probs, ref_feats, ref_unc
                    )

        self.X_student = self._student_X(X_train).copy()
        self.X_student['_p_teacher'] = p_raw

        return (1 - self.alpha) * p_tilde + self.alpha * y_arr


    def _is_auto_threshold(self):
        return isinstance(self.threshold, str)

    def _choose_threshold(self, p_val, y_val):
        """
        Maximize balanced accuracy minus the prevalence penalty.
        Automatic version is left out in our paper version.
        """
        p_val = np.asarray(p_val, float)
        y_val = np.asarray(y_val, int)
        qs = np.linspace(0.01, 0.99, 199)
        cand = np.unique(np.quantile(p_val, qs))
        cand = np.clip(cand, self.clip_eps, 1 - self.clip_eps)

        pi = float(np.mean(y_val))
        best_t, best_score = 0.5, -np.inf
        for t in cand:
            yhat = (p_val >= t).astype(int)
            bac = balanced_accuracy_score(y_val, yhat)
            prev_pen = abs(np.mean(yhat) - pi)
            score = bac - self.prevalence_alpha * prev_pen
            if score > best_score:
                best_score, best_t = score, float(t)
        return float(np.clip(best_t, self.clip_eps, 1 - self.clip_eps))


    def fit(self, X, y):
        X_all = copy.deepcopy(X)
        self._ensure_composite_sensitive(X_all)
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError('y must have exactly one column for binary classification.')
            y_all = y.iloc[:, 0]
        else:
            y_all = y

        p_tilde = self._preprocess_ot(X_all, y_all)

        start = time.time()
        if self.proba_output:
            self.student.fit(self.X_student, p_tilde)
        else:
            self.student.fit(self._student_X(X_all), p_tilde)

        if self._is_auto_threshold():
            p_all = self.predict_proba(X_all)
            self.threshold_ = self._choose_threshold(p_all, y_all)
        else:
            self.threshold_ = float(self.threshold)
        return self

    def predict_proba(self, X_test):
        X_test = copy.deepcopy(X_test)
        self._ensure_composite_sensitive(X_test)
        if self.proba_output:
            X_student_test = self._student_X(X_test).copy()
            X_student_test['_p_teacher'] = self.teacher.predict_proba(X_test)[:, 1]
            p = self.student.predict(X_student_test)
        else:
            p = self.student.predict(self._student_X(X_test))
        p = np.asarray(p, dtype=float)
        return np.clip(p, self.clip_eps, 1 - self.clip_eps)

    def predict(self, X_test):
        start = time.time()
        p = self.predict_proba(X_test)
        t = self.threshold_ if self.threshold_ is not None else float(self.threshold)
        return (p >= t).astype(int)