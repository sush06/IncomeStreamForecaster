"""Resolve posted inflows in a single consumer's as-of snapshot.

No learned state crosses snapshots. Exact templates are atomic, so the resolver
can join variants but cannot split distinct payers hidden by the same template.
"""
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import combinations
from statistics import median
import re

from income_stream_forecaster.classification.income_models import stream_key

METHODS = ("exact", "fuzzy", "tfidf", "behavior", "hybrid")
_STOP = set("payroll direct dep deposit ach credit payment payout salary dir p pd ppd inc llc corp corporation id date".split())


@lru_cache(maxsize=8192)
def _name(template):
    return tuple(t for t in re.findall("[a-z]+", template) if t not in _STOP)


@lru_cache(maxsize=32768)
def _fuzzy(left, right):
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


@lru_cache(maxsize=2048)
def _cosines(keys):
    """IDF estimated from the distinct templates in this snapshot only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4)).fit_transform(keys)
    return linear_kernel(X)


def _behavior(a,b):
    days = sorted(r.day for r in a+b)
    gaps = [v-u for u,v in zip(days,days[1:])]
    left, right = median(r.amount for r in a), median(r.amount for r in b)
    ratio = min(left,right)/max(left,right)
    if not min(gaps) or ratio < .45:
        return None
    regularity = max(sum(abs(g-period)<=2 for g in gaps)/len(gaps)
                     for period in (7,14,15,30))
    # Short histories provide only weak cadence evidence.
    weight = min(1,len(gaps)/3)
    return .65*ratio + .35*(weight*regularity + (1-weight)*.5)


def _identity(a,b):
    x,y = _name(a),_name(b)
    # Don't collapse a subsidiary with its parent by dropping extra words.
    if not x or len(x)!=len(y):
        return 0
    score = 0
    for l,r in zip(x,y):
        if l[0]!=r[0]:
            return 0
        consonants = lambda s: re.sub("[aeiou]", "", s)
        score += max(_fuzzy(l,r), .92*_fuzzy(consonants(l),consonants(r)))
    return score/len(x)


def _groups(keys, scores, threshold):
    """Strongest pairs first, with every cross-pair required to pass."""
    groups = [{i} for i in range(len(keys))]
    for (i,j),score in sorted(scores.items(), key=lambda p:-p[1]):
        if score < threshold:
            break
        a,b = groups[i],groups[j]
        if a is b:
            continue
        if all(scores[min(x,y),max(x,y)]>=threshold for x in a for y in b):
            merged = a|b
            for k in merged:
                groups[k] = merged
    return {key:keys[min(groups[i])] for i,key in enumerate(keys)}


def resolve(rows, method, threshold=.75):
    """Return a cluster key per input row. Threshold applies only to hybrid."""
    if method not in METHODS:
        raise ValueError(method)
    labels = [stream_key(r.description) for r in rows]
    if method=="exact" or len(set(labels))<2:
        return labels
    buckets = defaultdict(list)
    for k,r in zip(labels,rows):
        buckets[k].append(r)
    keys = tuple(sorted(buckets))
    cosine = _cosines(keys) if method=="tfidf" else None
    scores = {}
    for i,j in combinations(range(len(keys)),2):
        a,b = keys[i],keys[j]
        if method=="fuzzy":
            score = _fuzzy(a,b)
        elif method=="tfidf":
            score = cosine[i,j]
        else:
            affinity = _behavior(buckets[a],buckets[b])
            if affinity is None:
                score = -1
            elif method=="behavior":
                score = affinity
            else:
                score = .8*_identity(a,b) + .2*affinity
        scores[i,j] = score
    cutoff = dict(fuzzy=.80,tfidf=.70,behavior=.90,hybrid=threshold)[method]
    mapping = _groups(keys,scores,cutoff)
    return [mapping[k] for k in labels]
