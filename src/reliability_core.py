"""Frozen inference and exact interventional SHAP for affine log-odds models."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, matthews_corrcoef
from domain_adaptation import coral_align
from tca import LinearTCA

FEATURES = ['wmc','dit','noc','cbo','rfc','lcom','ca','ce','npm','lcom3','loc','dam','moa','mfa','cam','ic','cbm','amc','max_cc','avg_cc']
METHODS = ['logistic', 'coral_mean_logistic', 'linear_tca_logistic']

def array(x):
    if isinstance(x, pd.DataFrame):
        if list(x.columns) != FEATURES:
            raise ValueError('Supply exactly the 20 FEATURES in schema order.')
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError('Expected finite n by 20 original metrics.')
    return x

class FrozenPipeline:
    def fit(self, source, labels, target, method):
        if method not in METHODS:
            raise ValueError(method)
        source, target = array(source), array(target)
        self.method = method
        self.scaler = StandardScaler().fit(source)
        s, t = self.scaler.transform(source), self.scaler.transform(target)
        self.adapter = self.component_scaler = None
        if method == 'coral_mean_logistic':
            # Training-only source alignment; inference target is NOT aligned again.
            self.coral_source_reference = s.copy()
            self.coral_target_reference = t.copy()
            s = coral_align(s, t, ridge=1.0)
        elif method == 'linear_tca_logistic':
            self.adapter = LinearTCA(10, 1.0, 1e-8).fit(s, t)
            s = self.adapter.transform(s)
            self.component_scaler = StandardScaler().fit(s)
            s = self.component_scaler.transform(s)
        self.classifier = LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000).fit(s, labels)
        w = self.classifier.coef_[0].copy()
        b = float(self.classifier.intercept_[0])
        if self.adapter is not None:
            v = w / self.component_scaler.scale_
            w = self.adapter.components_ @ v
            b -= self.component_scaler.mean_ @ v + self.adapter.mean_ @ w
        self.raw_weight = w / self.scaler.scale_
        self.raw_intercept = b - self.scaler.mean_ @ self.raw_weight
        self.source_min, self.source_max = source.min(0), source.max(0)
        return self

    def representation(self, x):
        z = self.scaler.transform(array(x))
        if self.adapter is not None:
            z = self.component_scaler.transform(self.adapter.transform(z))
        return z

    def log_odds(self, x):
        return self.classifier.decision_function(self.representation(x))

    def scores(self, x):
        return self.classifier.predict_proba(self.representation(x))[:, 1]

    def explain(self, x, background):
        # Exact original-coordinate interventional SHAP of the COMPLETE logit.
        # This derives the function coefficients, NOT a backprojection of latent SHAP.
        x, background = array(x), array(background)
        mean = background.mean(0)
        phi = (x - mean) * self.raw_weight
        base = float(self.raw_intercept + mean @ self.raw_weight)
        np.testing.assert_allclose(base + phi.sum(1), self.log_odds(x), atol=1e-8, rtol=1e-8)
        return phi, base

def performance(y, scores):
    pred = scores >= .5
    return dict(average_precision=average_precision_score(y, scores), roc_auc=roc_auc_score(y, scores),
                f1=f1_score(y,pred,zero_division=0), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), mcc=matthews_corrcoef(y,pred))

def top_set(v, k, epsilon=1e-8):
    a = np.round(np.abs(v), 10)
    positive = a[a > epsilon]
    if not len(positive):
        return set()
    cutoff = np.sort(positive)[-min(k,len(positive))]
    return set(np.flatnonzero((a >= cutoff) & (a > epsilon)))

def stability(phis, scores, ks=(3,5), epsilon=1e-8):
    """Pairwise repetitions, then per-instance means; undefined entries remain NaN."""
    phis, scores = np.asarray(phis), np.asarray(scores)
    if not np.isfinite(phis).all() or not np.isfinite(scores).all():
        raise ValueError('Non-finite stability inputs.')
    rows = []
    for i in range(phis.shape[1]):
        pairs = []
        for u,v in itertools.combinations(range(len(phis)),2):
            a,b = phis[u,i], phis[v,i]
            row = {}
            for k in ks:
                aa,bb = top_set(a,k,epsilon), top_set(b,k,epsilon)
                row[f'jaccard_{k}'] = len(aa&bb)/len(aa|bb) if aa|bb else np.nan
            ra,rb = rankdata(np.round(np.abs(a),10)),rankdata(np.round(np.abs(b),10))
            row['rank_correlation'] = np.corrcoef(ra,rb)[0,1] if np.std(ra)>0 and np.std(rb)>0 else np.nan
            ma,mb = np.abs(a)>epsilon,np.abs(b)>epsilon
            both, either = ma&mb,ma|mb
            row['sign_agreement'] = np.mean(np.sign(a[both])==np.sign(b[both])) if both.any() else np.nan
            row['material_overlap'] = both.sum()/either.sum() if either.any() else np.nan
            row['label_agreement'] = float((scores[u,i]>=.5)==(scores[v,i]>=.5))
            pairs.append(row)
        result = pd.DataFrame(pairs).mean().to_dict()
        result['score_std'] = float(np.std(scores[:,i]))
        rows.append(result)
    return pd.DataFrame(rows)

def select(inner, tolerance=.02, k=5):
    if tolerance < 0:
        raise ValueError('Tolerance must be nonnegative.')
    mean = inner.groupby('method')[['average_precision',f'jaccard_{k}']].mean().reindex(METHODS)
    best = mean.average_precision.max()
    # Candidate order resolves exact ties; missing stability is worst, never perfect.
    perf = max(METHODS,key=lambda m:(mean.loc[m,'average_precision'],-METHODS.index(m)))
    eligible = [m for m in METHODS if mean.loc[m,'average_precision'] >= best-tolerance-1e-12]
    reliable = max(eligible,key=lambda m:(float(mean.loc[m,f'jaccard_{k}']) if pd.notna(mean.loc[m,f'jaccard_{k}']) else -np.inf,
                                         mean.loc[m,'average_precision'],-METHODS.index(m)))
    return perf,reliable,mean

def budget_curve(y, scores, loc, ids, fractions):
    """Whole classes, score descending; stable ID ties; stop at first unaffordable class.
    Zero-LOC classes are cost-free and included even at zero budget, explicitly reported.
    """
    order = np.lexsort((np.asarray(ids,dtype=str), -np.asarray(scores)))
    loc,y = np.asarray(loc,float),np.asarray(y,int)
    if (loc<0).any() or loc.sum()<=0:
        raise ValueError('Invalid LOC.')
    free = np.flatnonzero(loc==0)
    paid = [i for i in order if loc[i]>0]
    cumulative = np.cumsum(loc[paid])
    out=[]
    for fraction in fractions:
        taken = np.asarray(paid,dtype=int)[cumulative <= fraction*loc.sum()+1e-10]
        found = y[free].sum()+y[taken].sum()
        out.append(dict(budget_fraction=fraction, recall_loc=found/y.sum() if y.sum() else np.nan,
                        inspected_classes=len(free)+len(taken), spent_loc=loc[taken].sum(),
                        zero_loc_classes=len(free),zero_loc_defective=int(y[free].sum())))
    return out
