"""Income detection earned-income detection candidates (development data only).

Binary question: is a positive posted inflow earned income (taxonomy.earned)?

Candidates
  rule      forecast.identify, unchanged from Baseline. Probability 1 or 0.
  text      word (1-2) plus character (2-5, word-bounded) TF-IDF, logistic regression.
  behavior  LightGBM on as-of behavioral features only (no description tokens).
  hybrid    equal-weight mean of the text and behavior probabilities. The weights
            are fixed, not learned: on generator training rows some cue is always
            perfect (the rule on standard vocabulary, text on seen templates), and
            a learned combiner then ignores everything else.
  hybrid_stacked  the first design: LightGBM on the behavioral features, the rule
            flag and a text probability cross-fitted by consumer. Kept for
            comparison; it fails on held-out templates (see the report).

Features are computed for each revision AS OF ITS OWN available_on date: the
history is annotation.as_of_view(consumer rows, available_on) without the row
itself, so nothing that becomes visible later can change them. Counterparty
history is keyed by the normalized description template (leakage.template),
which is a visible description, not a payer id. Source, consumer, account and
transaction identifiers, generator labels, payer and stream ids, gold mappings
and future outcomes are never features: account ids are only compared for
equality (a mirror outflow must be in a different account).

Predicted streams: a predicted-earned row joins the cluster named by its
consumer and stream_key(description). The rule keeps its own payer name.
"""
import bisect
import math
import pickle
import time
from collections import defaultdict
from datetime import date
from functools import lru_cache
from typing import NamedTuple
import numpy as np
# Import order matters on this Windows workspace: if lightgbm's native library loads
# before scikit-learn's, LGBMClassifier.fit raises an access violation in set_label.
import sklearn.linear_model                                     # noqa: F401  (load first)
import lightgbm                                                 # noqa: F401
from income_stream_forecaster import forecast
from income_stream_forecaster import leakage
from income_stream_forecaster.classification import taxonomy

FEATURES = ('log_amount','whole_dollars','round_hundred','weekday','day_of_month','availability_lag','is_checking',
            'prior_same','days_since_same','median_gap','gap_cv','share_gap_7','share_gap_14',
            'share_gap_semimonthly','share_gap_monthly','amount_ratio','amount_cv','exact_amount_share',
            'dom_match_share','mirror_outflow','same_amount_outflows_30','inflows_90','templates_90',
            'template_dollar_share_90','history_days')
FORBIDDEN = ('source_id','consumer_id','account_id','transaction_id','payer_id','stream_id','label','annotator',
             'evidence','generator','suite','person','cohort')
HISTORY_DAYS, CONSUMER_DAYS, MIRROR_DAYS = 180, 90, 2
NAN = float('nan')
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0, random_state=7, deterministic=True,
                  force_row_wise=True, n_jobs=4, verbose=-1)
TEXT_C = 4.0
OOF_FOLDS = 5


def key(t):
    return t.source_id,t.account_id,t.transaction_id


def rkey(t):
    return t.source_id,t.account_id,t.transaction_id,t.revision


@lru_cache(maxsize=None)
def stream_key(description):
    return leakage.template(description)


@lru_cache(maxsize=None)
def _ord(iso):
    return date.fromisoformat(iso).toordinal()


class _Row(NamedTuple):
    description: str
    amount: int


def rule_payer(t):
    """forecast.identify, unchanged, on a schema.Txn."""
    return forecast.identify(_Row(t.description,t.amount_cents))


def earned_label(name):
    return int(taxonomy.earned(name))


# ---- as-of behavioral features ----

class _Index:
    """Visible posted rows of one consumer, indexed for counterparty and mirror lookups."""

    def __init__(self):
        self.visible = {}                                  # key -> latest revision (any status)
        self.by_temp = defaultdict(lambda:([],[]))         # template -> (sorted ords, entries (ord, cents, key))
        self.outflows = defaultdict(list)                  # abs cents -> [(ord, account, key)]
        self.first = None

    def _drop(self, t):
        if t.status != 'posted':
            return
        o = _ord(t.posted_on)
        if t.amount_cents > 0:
            ords, entries = self.by_temp[stream_key(t.description)]
            i = next(i for i,e in enumerate(entries) if e[2] == key(t))
            del ords[i], entries[i]
        else:
            lst = self.outflows[-t.amount_cents]
            lst.remove((o,t.account_id,key(t)))

    def add(self, t):
        old = self.visible.get(key(t))
        if old is not None:
            self._drop(old)
        self.visible[key(t)] = t
        if t.status != 'posted':
            return
        o = _ord(t.posted_on)
        self.first = o if self.first is None else min(self.first,o)
        if t.amount_cents > 0:
            ords, entries = self.by_temp[stream_key(t.description)]
            i = bisect.bisect_right(ords,o)
            ords.insert(i,o)
            entries.insert(i,(o,t.amount_cents,key(t)))
        else:
            self.outflows[-t.amount_cents].append((o,t.account_id,key(t)))


def _dom_close(a, b):
    d = abs(a-b)
    return min(d,31-d) <= 2


def _median(xs):
    s, n = sorted(xs), len(xs)
    return s[n//2] if n % 2 else (s[n//2-1]+s[n//2])/2


def _cv(xs):
    m = sum(xs)/len(xs)
    return math.sqrt(sum((x-m)**2 for x in xs)/len(xs))/m if m else NAN


@lru_cache(maxsize=None)
def _dom(o):
    return date.fromordinal(o).day


def _row_features(t, ix):
    o, cents, own = _ord(t.posted_on), t.amount_cents, key(t)
    posted = date.fromordinal(o)
    temp = stream_key(t.description)
    ords, entries = ix.by_temp[temp]
    lo, hi = bisect.bisect_right(ords,o-HISTORY_DAYS), bisect.bisect_right(ords,o)
    prior = [e for e in entries[lo:hi] if e[2] != own]
    days = [e[0] for e in prior]
    amounts = [e[1] for e in prior]
    f = dict.fromkeys(FEATURES,NAN)
    f.update(log_amount=math.log10(cents/100), whole_dollars=float(cents % 100 == 0),
             round_hundred=float(cents % 10000 == 0), weekday=float(posted.weekday()), day_of_month=float(posted.day),
             availability_lag=float(_ord(t.available_on)-o), is_checking=float(t.account_subtype == 'checking'),
             prior_same=float(len(prior)), history_days=float(o-ix.first) if ix.first is not None else 0.0)
    if prior:
        f['days_since_same'] = float(o-days[-1])
        med = _median(amounts)
        f['amount_ratio'] = cents/med if med else NAN
        f['exact_amount_share'] = sum(a == cents for a in amounts)/len(amounts)
        f['dom_match_share'] = sum(_dom_close(_dom(d),posted.day) for d in days)/len(days)
        if len(amounts) >= 2:
            f['amount_cv'] = _cv(amounts)
    seq = days+[o]
    gaps = [b-a for a,b in zip(seq,seq[1:])]
    if gaps:
        n = len(gaps)
        f['median_gap'] = float(_median(gaps))
        f['gap_cv'] = _cv(gaps)
        f['share_gap_7'] = sum(abs(g-7) <= 1 for g in gaps)/n
        f['share_gap_14'] = sum(abs(g-14) <= 2 for g in gaps)/n
        f['share_gap_semimonthly'] = sum(12 <= g <= 18 for g in gaps)/n
        f['share_gap_monthly'] = sum(abs(g-30.5) <= 3.5 for g in gaps)/n
    outs = ix.outflows.get(cents,())
    f['mirror_outflow'] = float(any(abs(d-o) <= MIRROR_DAYS and acct != t.account_id for d,acct,_ in outs))
    f['same_amount_outflows_30'] = float(sum(abs(d-o) <= 30 for d,_,_ in outs))
    n = dollars = mine = 0
    temps = 0
    for other,(tords,tentries) in ix.by_temp.items():
        a, b = bisect.bisect_right(tords,o-CONSUMER_DAYS), bisect.bisect_right(tords,o)
        window = [e for e in tentries[a:b] if e[2] != own]
        if window:
            temps += 1
            n += len(window)
            s = sum(e[1] for e in window)
            dollars += s
            if other == temp:
                mine += s
    f.update(inflows_90=float(n),templates_90=float(temps),template_dollar_share_90=mine/dollars if dollars else NAN)
    return [f[k] for k in FEATURES]


def features(rows):
    """{(source, account, transaction, revision): feature list} for every positive posted revision
    that is the latest one at the end of its available_on date. Computed per consumer, as of that date."""
    by_consumer = defaultdict(list)
    for t in rows:
        by_consumer[t.consumer_id].append(t)
    out = {}
    for cons in by_consumer.values():
        order = sorted(cons,key=lambda t:(t.available_on,t.revision,t.posted_on or '',t.transaction_id,t.account_id))
        ix, i = _Index(), 0
        while i < len(order):
            day, batch = order[i].available_on, []
            while i < len(order) and order[i].available_on == day:
                batch.append(order[i])
                i += 1
            for t in batch:
                ix.add(t)
            for t in batch:
                if t.status == 'posted' and t.amount_cents > 0 and ix.visible[key(t)] is t:
                    out[rkey(t)] = _row_features(t,ix)
    return out


# ---- candidates ----

def _sizeof(obj):
    return len(pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL))


class Rule:
    name = 'rule'

    def fit(self, descriptions, X, y, groups, amounts):
        return self

    def proba(self, descriptions, X, amounts):
        return np.array([float(forecast.identify(_Row(d,a)) is not None) for d,a in zip(descriptions,amounts)])

    def size(self):
        return 0

    def importance(self):
        return {}


def _vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    return FeatureUnion([('word',TfidfVectorizer(analyzer='word',ngram_range=(1,2),lowercase=True,sublinear_tf=True,
                                                 token_pattern=r'(?u)\b\w+\b')),
                         ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),lowercase=True,sublinear_tf=True))])


class Text:
    name = 'text'

    def fit(self, descriptions, X, y, groups=None, amounts=None):
        from sklearn.linear_model import LogisticRegression
        self.vec = _vectorizer().fit(descriptions)                # training rows only
        self.lr = LogisticRegression(C=TEXT_C,max_iter=2000,solver='liblinear',random_state=0).fit(self.vec.transform(descriptions),y)
        return self

    def proba(self, descriptions, X=None, amounts=None):
        return self.lr.predict_proba(self.vec.transform(descriptions))[:,1]

    def size(self):
        return _sizeof((self.vec,self.lr))

    def importance(self, n=12):
        names = np.concatenate([[f'{p}:{t}' for t in v.get_feature_names_out()] for p,v in self.vec.transformer_list])
        coef = self.lr.coef_[0]
        order = np.argsort(coef)
        return {'most_earned':[(names[i],round(float(coef[i]),3)) for i in order[::-1][:n]],
                'least_earned':[(names[i],round(float(coef[i]),3)) for i in order[:n]]}


class Behavior:
    name = 'behavior'
    columns = FEATURES

    def _matrix(self, descriptions, X, amounts):
        return np.asarray(X,float)

    def fit(self, descriptions, X, y, groups=None, amounts=None):
        import lightgbm
        self.model = lightgbm.LGBMClassifier(**LGB_PARAMS).fit(self._matrix(descriptions,X,amounts),np.asarray(y))
        return self

    def proba(self, descriptions, X, amounts):
        return self.model.predict_proba(self._matrix(descriptions,X,amounts))[:,1]

    def size(self):
        return len(self.model.booster_.model_to_string().encode('utf8'))

    def importance(self):
        gain = self.model.booster_.feature_importance(importance_type='gain')
        total = gain.sum() or 1.0
        return dict(sorted(((c,round(float(g/total),4)) for c,g in zip(self.columns,gain)),key=lambda x:-x[1]))


def consumer_folds(groups, k=OOF_FOLDS):
    order = {g:i % k for i,g in enumerate(sorted(set(groups)))}
    return [order[g] for g in groups]


class Hybrid:
    """Equal-weight mean of the text and behavior probabilities (fixed weights, nothing learned on top)."""
    name = 'hybrid'
    columns = FEATURES

    def fit(self, descriptions, X, y, groups=None, amounts=None):
        self.text = Text().fit(descriptions,X,y)
        self.behavior = Behavior().fit(descriptions,X,y)
        return self

    def proba(self, descriptions, X, amounts):
        return (self.text.proba(descriptions)+self.behavior.proba(descriptions,X,amounts))/2

    def size(self):
        return self.text.size()+self.behavior.size()

    def importance(self):
        return {'behavior_gain':self.behavior.importance(),'text':self.text.importance()}


class Stacked(Behavior):
    """First hybrid design: behavioral features + rule flag + text probability cross-fitted by consumer.

    On generator training rows the rule flag and the out-of-fold text score are
    near-perfect, so the booster learns to ignore behavior; it then fails on
    templates it has not seen. Kept as a comparison, not as a candidate.
    """
    name = 'hybrid_stacked'
    columns = FEATURES+('rule_flag','text_probability')

    def fit(self, descriptions, X, y, groups, amounts):
        descriptions, y = list(descriptions), np.asarray(y)
        f = np.asarray(consumer_folds(list(groups)))
        oof = np.zeros(len(y))
        for k in range(OOF_FOLDS):
            tr, te = f != k, f == k
            if te.any() and len(set(y[tr].tolist())) == 2:
                m = Text().fit([d for d,b in zip(descriptions,tr) if b],None,y[tr])
                oof[te] = m.proba([d for d,b in zip(descriptions,te) if b])
            elif te.any():
                oof[te] = y[tr].mean() if tr.any() else 0.5
        self.text = Text().fit(descriptions,None,y)                 # all training rows, used for prediction
        self.rule = Rule()
        M = np.column_stack([np.asarray(X,float),self.rule.proba(descriptions,None,amounts),oof])
        self.model = lightgbm.LGBMClassifier(**LGB_PARAMS).fit(M,y)
        return self

    def _matrix(self, descriptions, X, amounts):
        return np.column_stack([np.asarray(X,float),self.rule.proba(descriptions,None,amounts),
                                self.text.proba(descriptions)])

    def size(self):
        return super().size()+self.text.size()


CANDIDATES = {'rule':Rule,'text':Text,'behavior':Behavior,'hybrid':Hybrid,'hybrid_stacked':Stacked}


def fit_timed(name, descriptions, X, y, groups, amounts):
    start = time.perf_counter()
    m = CANDIDATES[name]().fit(descriptions,X,y,groups,amounts)
    return m, time.perf_counter()-start


def select_threshold(p, y, cents, grid=None):
    """Threshold maximizing earned-dollar F1 on development (validation) rows.

    Ties (a flat optimum, common when classes separate cleanly) go to the
    threshold nearest 0.5, not to an edge of the grid."""
    grid = np.round(np.arange(0.05,0.951,0.01),2) if grid is None else grid
    p, y, w = np.asarray(p), np.asarray(y).astype(bool), np.abs(np.asarray(cents,float))
    f1s = []
    for t in grid:
        hat = p >= t
        tp, fp, fn = w[hat & y].sum(), w[hat & ~y].sum(), w[~hat & y].sum()
        f1s.append(2*tp/(2*tp+fp+fn) if tp else 0.0)
    best = max(f1s)
    return float(min((t for t,f in zip(grid,f1s) if f >= best-1e-12),key=lambda t:(abs(t-0.5),t)))


def clusters(rows, hat, candidate):
    """Predicted stream per predicted-earned row, namespaced by consumer. None for not earned."""
    out = []
    for t,h in zip(rows,hat):
        if not h:
            out.append(None)
        elif candidate == 'rule':
            out.append(f'{t.consumer_id}|{rule_payer(t)}')
        else:
            out.append(f'{t.consumer_id}|{stream_key(t.description)}')
    return out
