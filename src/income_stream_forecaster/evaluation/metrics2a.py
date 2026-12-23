"""Metric utilities for Development income extraction (no models here).

Inputs are plain dicts keyed by transaction key, so the same functions score a
development run and a frozen evaluation. Undefined ratios are 0.0 for
precision/recall/F1 (nothing predicted or nothing to find) and None where a
ratio has no meaning (share of gap closed when the baseline has no gap).
"""
from collections import Counter, defaultdict
from math import comb
import numpy as np
from income_stream_forecaster.evaluation import evaluate


def _div(a, b):
    return a/b if b else 0.0


def _prf(tp, fp, fn):
    p, r = _div(tp,tp+fp), _div(tp,tp+fn)
    return p, r, _div(2*p*r,p+r)


def _same_keys(gold, pred):
    if set(gold) != set(pred):
        raise ValueError('gold and pred must have the same keys')


def classification(gold, pred):
    _same_keys(gold,pred)
    labels = sorted(set(gold.values())|set(pred.values()))
    confusion = Counter((gold[k],pred[k]) for k in gold)
    per = {}
    for c in labels:
        tp = confusion[c,c]
        fp = sum(v for (g,p),v in confusion.items() if p == c and g != c)
        fn = sum(v for (g,p),v in confusion.items() if g == c and p != c)
        p, r, f = _prf(tp,fp,fn)
        per[c] = {'precision':p,'recall':r,'f1':f,'support':tp+fn}
    return {'per_class':per,'macro_f1':float(np.mean([v['f1'] for v in per.values()])) if per else 0.0,
            'accuracy':_div(sum(confusion[c,c] for c in labels),len(gold)),'confusion':dict(confusion),'n':len(gold)}


def binary(gold, pred, positive):
    _same_keys(gold,pred)
    tp = sum(gold[k] in positive and pred[k] in positive for k in gold)
    fp = sum(gold[k] not in positive and pred[k] in positive for k in gold)
    fn = sum(gold[k] in positive and pred[k] not in positive for k in gold)
    p, r, f = _prf(tp,fp,fn)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':f}


def dollar_weighted(gold, pred, cents, positive):
    _same_keys(gold,pred)
    w = lambda cond:sum(abs(cents[k]) for k in gold if cond(k))
    tp = w(lambda k:gold[k] in positive and pred[k] in positive)
    fp = w(lambda k:gold[k] not in positive and pred[k] in positive)
    fn = w(lambda k:gold[k] in positive and pred[k] not in positive)
    p, r, f = _prf(tp,fp,fn)
    return {'tp_cents':tp,'fp_cents':fp,'fn_cents':fn,'precision':p,'recall':r,'f1':f}


def confusion_dollars(gold, pred, cents):
    _same_keys(gold,pred)
    out = defaultdict(int)
    for k in gold:
        if gold[k] != pred[k]:
            out[gold[k],pred[k]] += abs(cents[k])
    return dict(out)


# ---- calibration and abstention ----

def reliability(probs, correct, bins=10):
    groups = defaultdict(list)
    for p,c in zip(probs,correct):
        groups[min(int(p*bins),bins-1)].append((p,c))
    return [{'bin':b,'count':len(v),'confidence':float(np.mean([p for p,_ in v])),'accuracy':float(np.mean([c for _,c in v]))}
            for b,v in sorted(groups.items())]


def ece(probs, correct, bins=10):
    n = len(probs)
    return sum(b['count']/n*abs(b['accuracy']-b['confidence']) for b in reliability(probs,correct,bins)) if n else 0.0


def brier(probs, outcomes):
    return float(np.mean([(p-o)**2 for p,o in zip(probs,outcomes)])) if probs else 0.0


def calibration(probs, outcomes, bins=10):
    """Calibration of one kind of probability against the outcome it predicts.

    Use it separately for predicted-class confidence (outcome: the label is right)
    and for earned-income probability (outcome: the gold label is earned).
    """
    return {'n':len(probs),'ece':ece(probs,outcomes,bins),'brier':brier(probs,outcomes),
            'reliability':reliability(probs,outcomes,bins)}


def risk_coverage(confidence, correct):
    """(coverage, risk) after accepting every prediction at or above each distinct confidence."""
    pairs = sorted(zip(confidence,correct),key=lambda x:-x[0])
    n, out, errors = len(pairs), [], 0
    for i,(c,ok) in enumerate(pairs):
        errors += not ok
        if i == n-1 or pairs[i+1][0] != c:
            out.append(((i+1)/n,errors/(i+1)))
    return out


def aurc(confidence, correct):
    curve = risk_coverage(confidence,correct)
    if not curve:
        return 0.0
    area, last = 0.0, 0.0
    for cov,risk in curve:
        area += (cov-last)*risk
        last = cov
    return area


def precision_at_coverage(confidence, correct, coverage):
    ok = [(c,r) for c,r in risk_coverage(confidence,correct) if c <= coverage+1e-12]
    return 1-ok[-1][1] if ok else None


def abstention(gold, pred, abstain='ambiguous'):
    _same_keys(gold,pred)
    kept = [k for k in gold if pred[k] != abstain]
    dropped = [k for k in gold if pred[k] == abstain]
    return {'coverage':_div(len(kept),len(gold)),
            'selective_accuracy':_div(sum(gold[k]==pred[k] for k in kept),len(kept)),
            'abstained_on_gold_ambiguous':sum(gold[k]==abstain for k in dropped),
            'abstained_on_gold_resolvable':sum(gold[k]!=abstain for k in dropped)}


# ---- payer grouping (scored on rows present in both gold and prediction) ----

def _shared(gold, pred):
    keys = sorted(set(gold)&set(pred),key=repr)
    return keys, Counter((gold[k],pred[k]) for k in keys), Counter(gold[k] for k in keys), Counter(pred[k] for k in keys)


def pairwise(gold, pred):
    keys, nij, a, b = _shared(gold,pred)
    tp = sum(comb(v,2) for v in nij.values())
    gp, pp = sum(comb(v,2) for v in a.values()), sum(comb(v,2) for v in b.values())
    p, r = _div(tp,pp), _div(tp,gp)
    f = _div(2*p*r,p+r)
    return {'precision':p if pp else 1.0,'recall':r if gp else 1.0,'f1':f if (pp and gp) else float(pp==gp==0),'n':len(keys)}


def bcubed(gold, pred):
    keys, nij, a, b = _shared(gold,pred)
    if not keys:
        return {'precision':0.0,'recall':0.0,'f1':0.0,'n':0}
    p = float(np.mean([nij[gold[k],pred[k]]/b[pred[k]] for k in keys]))
    r = float(np.mean([nij[gold[k],pred[k]]/a[gold[k]] for k in keys]))
    return {'precision':p,'recall':r,'f1':_div(2*p*r,p+r),'n':len(keys)}


def ari(gold, pred):
    keys, nij, a, b = _shared(gold,pred)
    n = len(keys)
    if n < 2:
        return 1.0
    index = sum(comb(v,2) for v in nij.values())
    sa, sb = sum(comb(v,2) for v in a.values()), sum(comb(v,2) for v in b.values())
    expected = sa*sb/comb(n,2)
    top = (sa+sb)/2
    return 1.0 if top == expected else (index-expected)/(top-expected)


def split_merge(gold, pred, cents):
    """Dollar-weighted: split = gold-stream dollars outside its main predicted cluster; merge = the reverse."""
    keys = [k for k in gold if k in pred]
    total = sum(abs(cents[k]) for k in keys)
    by_gold, by_pred = defaultdict(Counter), defaultdict(Counter)
    for k in keys:
        by_gold[gold[k]][pred[k]] += abs(cents[k])
        by_pred[pred[k]][gold[k]] += abs(cents[k])
    lost = lambda groups:sum(sum(c.values())-max(c.values()) for c in groups.values())
    return {'split_rate':_div(lost(by_gold),total),'merge_rate':_div(lost(by_pred),total),'cents':total}


def stream_count_error(gold, pred, consumer_of):
    keys = [k for k in gold if k in pred]
    g, p = defaultdict(set), defaultdict(set)
    for k in keys:
        g[consumer_of[k]].add(gold[k])
        p[consumer_of[k]].add(pred[k])
    per = {c:len(p[c])-len(g[c]) for c in sorted(g)}
    vals = list(per.values())
    return {'per_consumer':per,'mean':float(np.mean(vals)) if vals else 0.0,
            'mean_abs':float(np.mean(np.abs(vals))) if vals else 0.0}


# ---- downstream forecasting ----

def label_gap(ids, candidate_err, true_err, baseline_err):
    """Gap = MAE(candidate labels) - MAE(true labels), with a paired consumer-cluster bootstrap CI."""
    cand, true, base = (np.asarray(x,float) for x in (candidate_err,true_err,baseline_err))
    gap, base_gap = float((cand-true).mean()), float((base-true).mean())
    lo, hi = evaluate.bootstrap(np.asarray(ids),cand-true)
    return {'gap':gap,'gap_ci':(float(lo),float(hi)),'baseline_gap':base_gap,
            'share_closed':(base_gap-gap)/base_gap if base_gap > 0 else None,
            'consumers':len(set(ids)),'windows':len(ids)}
