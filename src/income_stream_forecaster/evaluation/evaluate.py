"""Evaluation-only access to synthetic labels. Monetary scores in dollars."""
from collections import Counter
import numpy as np
from income_stream_forecaster.forecast import identify, predict, snapshot


def extraction(rows, labels):
    detected, truth, joint = Counter(),Counter(),Counter()
    counts = np.zeros(9,dtype=int)
    for r in rows:
        p = identify(r)
        y = labels.get((r.account,r.uid))
        flags = np.array([bool(p and y),bool(p),bool(y)])
        counts[:3] += flags
        counts[3:6] += flags*r.amount
        if p and y:
            detected[p] += 1
            truth[y] += 1
            joint[p,y] += 1
    for i,group in enumerate((joint,detected,truth)):
        counts[6+i] = sum(n*(n-1)//2 for n in group.values())
    return counts


def windows(sample,cuts):
    from income_stream_forecaster.data import coverage
    cohort,start,gaps,events,labels = sample
    results = []
    final = {}
    for event in sorted(events,key=lambda r:r.available):
        final[event.account,event.uid] = event
    for cut in cuts:
        days,status = coverage(cut,start,gaps)
        info = dict(cut=cut,cohort=cohort,days=days,status=status)
        results.append(info)
        if days<30:
            continue
        rows = snapshot(events,cut,days)
        pred = predict([(r,identify(r)) for r in rows],cut,days)
        oracle = predict([(r,labels.get((r.account,r.uid))) for r in rows],cut,days)
        # Order matches run.MODELS: last30, rate90, stream, oracle_rate90, oracle_stream.
        info['pred'] = tuple(v/100 for v in (*pred,oracle[1],oracle[2]))
        if status=='target':
            continue
        actual = sum(r.amount for r in final.values() if cut<r.day<=cut+30
                     and (r.account,r.uid) in labels and r.status=='posted')
        info['actual'] = actual/100
    return results


def calibrate(actual,pred):
    return np.quantile(np.subtract(actual,pred),[.1,.9])


def bounds(pred,offset):
    return np.maximum(0,np.asarray(pred)[:,None]+offset).T


def scores(ids,actual,pred,offset):
    low,high = bounds(pred,offset)
    width = high-low
    miss = np.maximum(low-actual,0)+np.maximum(actual-high,0)
    error = pred-actual
    idx = np.unique(ids,return_inverse=True)[1]
    totals = np.bincount(idx,weights=actual)
    errors = np.bincount(idx,weights=abs(error))
    valid = totals>0
    return dict(consumers=len(totals),windows=len(ids),mae=abs(error).mean(),
                bias=error.mean(),zero_total=int(sum(~valid)),
                median_wape=np.median(errors[valid]/totals[valid]) if valid.any() else None,
                coverage=(miss==0).mean(),median_width=np.median(width),
                interval_score=(width+10*miss).mean())


def bootstrap(ids,deltas):
    idx = np.unique(ids,return_inverse=True)[1]
    totals = np.bincount(idx,weights=deltas)
    counts = np.bincount(idx)
    rng = np.random.default_rng(481)
    means = []
    for _ in range(20):
        draws = rng.integers(0,len(counts),(100,len(counts)))
        means.extend(totals[draws].sum(axis=1)/counts[draws].sum(axis=1))
    return np.quantile(means,[.025,.975])
