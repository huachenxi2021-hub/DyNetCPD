"""ROI-based research reproductions of Cribben et al. (2013) DCR and Xu & Lindquist (2015) DCD.
Dependencies: numpy scipy scikit-learn. Index convention: cp=k splits Y[:k] and Y[k:].

These are transparent independent Python implementations, not authors' original code.
"""
from dataclasses import dataclass
from functools import lru_cache
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t, nct
from sklearn.covariance import graphical_lasso


def _check(Y):
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or not np.isfinite(Y).all() or Y.shape[0] < 4:
        raise ValueError('Y must be finite 2D (T,N), with at least 4 rows')
    return Y


def _pd(A, floor=1e-7):
    A = (A + A.T) / 2
    w = np.linalg.eigvalsh(A)
    if w[0] < floor:
        A = A + (floor - w[0]) * np.eye(len(A))
    return A


def _gaussian_score(Y, mu, cov):
    """-2 log likelihood without common Gaussian constant."""
    n = len(Y)
    C = (Y - mu).T @ (Y - mu) / n
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return np.inf
    return n * (logdet + np.trace(np.linalg.solve(cov, C)))


def _refit_precision(S, support):
    """Unpenalized Gaussian graphical model MLE on fixed GLASSO zero pattern."""
    p = len(S)
    diag = np.arange(p)
    edges = np.array(np.where(np.triu(support, 1))).T.reshape(-1, 2)
    def assemble(x):
        P = np.diag(np.exp(np.clip(x[:p], -20, 20)))
        for v, (i, j) in zip(x[p:], edges):
            P[i, j] = P[j, i] = v
        return P
    def objective(x):
        P = assemble(x)
        sign, ld = np.linalg.slogdet(P)
        if sign <= 0:
            return 1e14 + np.dot(x, x), np.zeros(len(x))
        Pinv = np.linalg.inv(P)
        G = S - Pinv
        grad = np.r_[np.diag(G) * np.diag(P),
                     np.array([2 * G[i, j] for i, j in edges])]
        return np.sum(S * P) - ld, grad
    x0 = np.r_[np.log(1 / np.maximum(np.diag(S), 1e-5)), np.zeros(len(edges))]
    sol = minimize(objective, x0, jac=True, method='L-BFGS-B',
                   options={'maxiter': 150, 'ftol': 1e-8})
    P = assemble(sol.x)
    if np.linalg.slogdet(P)[0] <= 0:
        raise ArithmeticError('constrained refit not positive definite')
    return P


@dataclass
class ChangePointResult:
    change_points: list
    segments: list
    matrices: list
    candidate_points: list
    details: list
    method: str
    # Segments are half-open [start, end); matrices are per-segment.


class DCR:
    """Cribben, Wager & Lindquist (2013): GLASSO/BIC + stationary bootstrap.

    Computationally expensive, especially with larger numbers of ROIs.
    """
    def __init__(self, min_size=40, lambdas=None, alpha=0.05,
                 n_boot=50, mean_block=20, edge_boot=0,
                 edge_threshold=0.95, seed=1, refit=True):
        self.min_size = int(min_size)
        self.lambdas = np.asarray(lambdas if lambdas is not None
                                  else 2. ** (-np.arange(10)), dtype=float)
        self.alpha = float(alpha)
        self.n_boot = int(n_boot)
        self.mean_block = float(mean_block)
        self.edge_boot = int(edge_boot)
        self.edge_threshold = float(edge_threshold)
        self.seed = seed
        self.refit = bool(refit)
        if self.min_size < 3 or self.mean_block <= 0 or np.any(self.lambdas <= 0):
            raise ValueError('Invalid min_size, mean_block or lambdas')

    def fit(self, Y):
        Y = _check(Y)
        rng = np.random.default_rng(self.seed)
        T, p = Y.shape
        cache = {}

        def fit_segment(X):
            n = len(X)
            mean = X.mean(axis=0)
            S = (X - mean).T @ (X - mean) / n
            S = _pd(S)
            best = (np.inf, None, None)
            for lam in self.lambdas:
                try:
                    _, P = graphical_lasso(S, alpha=float(lam), max_iter=150, tol=1e-3)
                    supp = abs(P) > 1e-8
                    np.fill_diagonal(supp, True)
                    if self.refit:
                        P = _refit_precision(S, supp)
                    cov = np.linalg.inv(P)
                    k = int(np.triu(supp, 1).sum())
                    # Paper's BIC uses the off-diagonal edge count.
                    bic = _gaussian_score(X, mean, cov) + k * np.log(n)
                    if bic < best[0]:
                        best = (bic, P, lam)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError, ArithmeticError):
                    continue
            if best[1] is None:
                raise ArithmeticError('GLASSO failed at all lambdas')
            return best

        def seg(a, b):
            key = (a, b)
            if key not in cache:
                cache[key] = fit_segment(Y[a:b])
            return cache[key]

        candidates = []
        def recursive(a, b):
            if b - a < 2 * self.min_size:
                return
            base = seg(a, b)[0]
            scores = [(seg(a, k)[0] + seg(k, b)[0], k)
                      for k in range(a + self.min_size, b - self.min_size + 1)]
            score, k = min(scores)
            if score < base:
                candidates.append(k)
                recursive(a, k)
                recursive(k, b)
        recursive(0, T)
        candidates.sort()

        def station_boot(X):
            m = len(X)
            ix = np.empty(m, dtype=int)
            ix[0] = rng.integers(m)
            for i in range(1, m):
                ix[i] = rng.integers(m) if rng.random() < 1 / self.mean_block else (ix[i-1]+1) % m
            return X[ix]

        # Following 2013: locally re-evaluate each candidate relative to its next neighboring CP.
        bounds = [0] + candidates + [T]
        details = []
        significant = []
        for i, cp in enumerate(candidates, start=1):
            a, b = bounds[i-1], bounds[i+1]
            observed = seg(a, b)[0] - seg(a, cp)[0] - seg(cp, b)[0]
            sims = []
            if self.n_boot:
                for _ in range(self.n_boot):
                    Xb = station_boot(Y[a:b])
                    left = cp-a
                    b0 = fit_segment(Xb)[0]
                    b1 = fit_segment(Xb[:left])[0]
                    b2 = fit_segment(Xb[left:])[0]
                    sims.append(b0 - b1 - b2)
                lo, hi = np.quantile(sims, [self.alpha/2, 1-self.alpha/2])
                passed = bool(observed < lo or observed > hi)
            else:
                lo, hi = np.nan, np.nan
                passed = True  # explicitly disables significance screening
            if passed:
                significant.append(cp)
            details.append(dict(point=cp, bic_reduction=observed,
                                bootstrap_interval=(float(lo), float(hi)), significant=passed))

        segments = list(zip([0]+significant, significant+[T]))
        matrices = []
        for a,b in segments:
            P = seg(a,b)[1]
            d = np.sqrt(np.diag(P))
            R = -P / np.outer(d,d)
            np.fill_diagonal(R, 1)
            if self.edge_boot:
                count = np.zeros((p,p))
                for _ in range(self.edge_boot):
                    Xb = Y[a:b][rng.integers(b-a, size=b-a)]
                    Pb = fit_segment(Xb)[1]
                    count += (abs(np.triu(Pb, 1)) > 1e-8)
                keep = count / self.edge_boot >= self.edge_threshold
                keep = keep | keep.T
                np.fill_diagonal(keep, True)
                R[~keep] = 0
            matrices.append(R)
        self.result_ = ChangePointResult(significant, segments, matrices,
                                         candidates, details, 'DCR')
        return self.result_


class DCD:
    """Xu & Lindquist (2015): adaptive sparse covariance + parameterwise Welch tests.

    Note: positive-definite diagonal loading is a numerical safeguard not specified
    in the original paper; it preserves off-diagonal zeros.
    """
    def __init__(self, alpha=0.05, beta=0.05, eta=0.05, min_size=None,
                 effect_size=1., seed=1):
        self.alpha, self.beta, self.eta = float(alpha), float(beta), float(eta)
        self.min_size = min_size
        self.effect_size = float(effect_size)
        self.seed = seed

    def _minimum_size(self, p):
        if self.min_size is not None:
            return int(self.min_size)
        # Appendix A: normal/t approximation to two-sample test power,
        # Bonferroni alpha/J and beta/J, unit standardized effect size.
        for n in range(10, 10000):
            df = 2*n - 2
            crit = student_t.ppf(1-self.alpha/(2*p), df)
            noncentrality = self.effect_size * np.sqrt(n/2)
            miss = nct.cdf(crit, df, noncentrality) - nct.cdf(-crit, df, noncentrality)
            if miss <= self.beta / p:
                return n
        raise ValueError('Unable to determine minimum partition length')

    def fit(self, Y):
        Y = _check(Y)
        T,p = Y.shape
        min_size = self._minimum_size(p)
        if min_size < 3:
            raise ValueError('min_size must be >=3')
        # Upper triangle for covariance; p additional mean coordinates
        ui,uj = np.triu_indices(p)
        q = len(ui)

        def params(X, parent=None):
            n=len(X)
            mu=X.mean(axis=0)
            Z=X-mu
            S=Z.T@Z/n
            # Sparse mean tests with Bonferroni correction.
            zmean = np.abs(mu)/(np.sqrt(np.maximum(np.diag(S),1e-12)/n))
            mean_mask = zmean > norm.ppf(1-self.eta/(2*(p+q)))
            # Cai-Liu-type adaptive covariance thresholding, plug-in variance.
            W=Z[:,:,None]*Z[:,None,:]
            vari=np.mean((W-S)**2,axis=0)
            zcov = np.abs(S)/np.sqrt(np.maximum(vari,1e-14)/n)
            cov_mask = zcov > norm.ppf(1-self.eta/(2*(p+q)))
            np.fill_diagonal(cov_mask, True)
            if parent is not None:
                mean_mask &= parent[0]
                cov_mask &= parent[1]
            M=mu*mean_mask
            C=S*cov_mask
            C=_pd(C)
            return M,C,mean_mask,cov_mask

        def score(X,fit):
            mu,C=fit[:2]
            return -_gaussian_score(X,mu,C) # matches likelihood up to a factor

        def is_significant(X1,X2,f1,f2,parent):
            n1,n2=len(X1),len(X2)
            # Welch tests on raw sample mean and centered cross products.
            A=X1-X1.mean(0)
            B=X2-X2.mean(0)
            V1=np.column_stack([X1, (A[:,ui]*A[:,uj])])
            V2=np.column_stack([X2, (B[:,ui]*B[:,uj])])
            mask=np.r_[parent[0],parent[1][ui,uj]]
            m=mask.sum()
            if not m: return False, 1.
            v1=V1.var(0,ddof=1)/n1
            v2=V2.var(0,ddof=1)/n2
            se2=np.maximum(v1+v2,1e-20)
            tstat=np.abs(V1.mean(0)-V2.mean(0))/np.sqrt(se2)
            df=se2**2 / (v1**2/(n1-1)+v2**2/(n2-1)+1e-30)
            pvals=2*student_t.sf(tstat,df)
            pv=float(np.min(pvals[mask]))
            return pv < self.alpha/m, pv

        changes=[]
        details=[]
        def recurse(a,b,parent=None):
            X=Y[a:b]
            f0=params(X,parent)
            if b-a < 2*min_size:
                return
            base=score(X,f0)
            best=(-np.inf,None,None,None)
            for cp in range(a+min_size,b-min_size+1):
                left=Y[a:cp]; right=Y[cp:b]
                f1=params(left,(f0[2],f0[3]))
                f2=params(right,(f0[2],f0[3]))
                improvement=score(left,f1)+score(right,f2)-base
                if improvement>best[0]:
                    best=(improvement,cp,f1,f2)
            gain,cp,f1,f2=best
            if cp is None or gain<=0: return
            passed,pv=is_significant(Y[a:cp],Y[cp:b],f1,f2,(f0[2],f0[3]))
            details.append(dict(point=cp, likelihood_gain=float(gain),
                                min_pvalue=pv, significant=passed))
            if passed:
                changes.append(cp)
                recurse(a,cp,(f0[2],f0[3]))
                recurse(cp,b,(f0[2],f0[3]))
        recurse(0,T)
        changes.sort()
        segments=list(zip([0]+changes, changes+[T]))
        # Reconstruct corresponding inherited masks along the selected tree.
        matrices=[]
        def collect(a,b,parent=None):
            f=params(Y[a:b],parent)
            internal=[c for c in changes if a<c<b]
            if not internal:
                matrices.append((a, f[1]))
                return
            # Recursive tree can be recovered from recorded accepted split order.
            c=next(d['point'] for d in details if d['significant'] and a<d['point']<b)
            collect(a,c,(f[2],f[3]))
            collect(c,b,(f[2],f[3]))
        collect(0,T)
        matrices=[m for _,m in sorted(matrices)]
        self.result_=ChangePointResult(changes,segments,matrices,
                                       sorted(d['point'] for d in details),details,'DCD')
        return self.result_
