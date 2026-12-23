"""Recreate Income detection behavioral predictions on synthetic development histories."""
import math
from pathlib import Path
import json

OUT = Path('results/grouping')


def select(scores, threshold):
    if not all(0 <= p <= 1 and math.isfinite(p) for p in scores):
        raise ValueError("Invalid probability")
    return [bool(p >= threshold) for p in scores]


def prepare():
    import numpy as np
    from income_stream_forecaster.experiments import run_detection as r
    if r.verify_protected():
        raise ValueError('Earlier files changed')
    splits = r.split_people(2000)
    d, seconds = r.build_generator(splits)
    print('Features ready', d.n, seconds, flush=True)
    models, _ = r.fit_all(d,d.period('train'),names=('behavior',))
    mask = d['split'] != 'train'
    scores, _, _ = r.predict_all({'behavior':models['behavior']},d,mask)
    threshold = r.thresholds_for(scores,d,d.period('validation'))['behavior']
    if threshold != .95:
        raise ValueError('Unexpected classifier threshold')
    idx = np.flatnonzero(d['split']=='test')
    flags = select(scores['behavior'][idx],threshold)
    lookup = {}
    for i,flag in zip(idx,flags):
        group = f"{d['suite'][i]}-{d['person'][i]}"
        key = f"{d['account'][i]}:{d['uid'][i]}"
        bucket = lookup.setdefault(group,{})
        if key in bucket:
            raise ValueError('Duplicate event')
        bucket[key] = flag
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'detections.json').write_text(json.dumps(lookup,separators=(',',':')))
    print('Rows',len(flags),'threshold',threshold)


if __name__=='__main__':
    prepare()
