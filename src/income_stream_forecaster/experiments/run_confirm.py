"""Run a frozen confirmatory protocol: python run_confirm.py <protocol>

The protocol document must match the hash recorded here, which was taken when
the protocol was written. Seeds are overridden in this process only; data.py
is never edited. Baseline and earlier Forecasting outputs are verified before and after.
"""
import contextlib
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np

from income_stream_forecaster.data import CONFIG, CUTS, generate
from income_stream_forecaster.forecast import identify, snapshot
from income_stream_forecaster.evaluation.evaluate import windows, bootstrap
from income_stream_forecaster.evaluation.diagnose import tags
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.experiments.run_forecasting import verify_baseline, group_masks, migration

PROTOCOLS = {
    'calendar': dict(
        document='docs/calendar-confirmatory-protocol.md',
        sha256='6083939301d3f0c4b6f850883f28074570cc1795ee9ac3811e215a62e40ca2c3',
        seeds=(1200683,1370483), candidate='calendar', comparator='original', gig_margin=25.0,
        out='results/confirmation/calendar'),
    'calendar_v2': dict(
        document='docs/calendar-v2-confirmatory-protocol.md',
        sha256='6b0292bee4fda3e26a870ad28454f01467ff099de3f6ff7332a519b939281b3b',
        seeds=(2787855,2468733), candidate='calendar_v2', comparator='calendar', gig_margin=25.0,
        out='results/confirmation/calendar_v2'),
}
LABELS = ('true','inferred')
GROUPS = ('overall','unflagged_salaried','interruption','gig_only')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_document(path, digest):
    if sha256(path) != digest:
        raise SystemExit(f'Protocol {path} changed after it was frozen.')


@contextlib.contextmanager
def with_seeds(standard, stress):
    saved = CONFIG['seed'],CONFIG['stress_seed']
    CONFIG['seed'],CONFIG['stress_seed'] = standard,stress
    try:
        yield
    finally:
        CONFIG['seed'],CONFIG['stress_seed'] = saved


def outcome(primary_ci, gig_ci, margin):
    success = primary_ci[1] < 0
    gig = gig_ci[1] < margin
    if success and gig:
        conclusion = 'confirmed'
    elif success:
        conclusion = 'primary met, gig non-inferiority failed'
    elif primary_ci[0] > 0:
        conclusion = 'candidate worse'
    else:
        conclusion = 'inconclusive'
    return dict(success=bool(success),gig_non_inferior=bool(gig),adopt=bool(success and gig),conclusion=conclusion)


def model_functions():
    fns = dict(rate90=lambda p,c,d:forecast2.predict(p,c,d,'original')[0],
               original=lambda p,c,d:forecast2.predict(p,c,d,'original')[1],
               calendar=lambda p,c,d:forecast2.predict(p,c,d,'calendar')[1])
    counters = dict(calendar=forecast2.counter('calendar'))
    with contextlib.suppress(ImportError):
        from income_stream_forecaster.forecasting import calendar2
        fns['calendar_v2'] = lambda p,c,d:calendar2.predict(p,c,d)[1]
        counters['calendar_v2'] = calendar2.counter
    return fns,counters


def collect(suite, models, revised_counter):
    fns,_ = model_functions()
    rows = []
    for person in range(CONFIG['calibration_end'],CONFIG['consumers']):
        sample = generate(person,suite)
        cohort,start,gaps,events,labels = sample
        for w in windows(sample,CUTS['test']):
            if w['status']!='ok':
                continue
            cut,days = w['cut'],w['days']
            visible = snapshot(events,cut,days)
            out = dict(person=person,cut=cut,cohort=cohort,days=days,actual=w['actual'])
            for lab in LABELS:
                pairs = [(r,labels.get((r.account,r.uid)) if lab=='true' else identify(r)) for r in visible]
                for m in models:
                    out[f'{lab}_{m}'] = fns[m](pairs,cut,days)/100
            # The comparator must reproduce Baseline exactly.
            assert (out['true_rate90'],out['true_original'],out['inferred_rate90'],out['inferred_original']) == \
                (w['pred'][3],w['pred'][4],w['pred'][1],w['pred'][2])
            t0 = tags(events,labels,cut,days)
            t1 = tags(events,labels,cut,days,counter=revised_counter)
            out.update(event_original=t0['event'],event_revised=t1['event'])
            rows.append(out)
    return rows


def stats(rows, mask, model):
    actual = np.array([r['actual'] for r in rows])[mask]
    pred = np.array([r[model] for r in rows])[mask]
    return dict(windows=int(mask.sum()),consumers=len({r['person'] for r,m in zip(rows,mask) if m}),
                mae=float(abs(pred-actual).mean()),bias=float((pred-actual).mean()))


def paired(rows, mask, new, old):
    ids = np.array([r['person'] for r in rows])[mask]
    actual = np.array([r['actual'] for r in rows])[mask]
    d = abs(np.array([r[new] for r in rows])[mask]-actual)-abs(np.array([r[old] for r in rows])[mask]-actual)
    return dict(delta=float(d.mean()),ci=bootstrap(ids,d).tolist(),windows=int(mask.sum()),
                consumers=len(set(ids)),changed_windows=int((d!=0).sum()))


def main(name):
    start = perf_counter()
    p = PROTOCOLS[name]
    verify_document(p['document'],p['sha256'])
    verify_baseline()
    subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
    out = Path(p['out'])
    out.mkdir(parents=True, exist_ok=True)
    cand,comp = p['candidate'],p['comparator']
    models = list(dict.fromkeys(['rate90','original',comp,cand]))
    _,counters = model_functions()
    meta = dict(protocol=name,document=p['document'],document_sha256=p['sha256'],seeds=p['seeds'],
                candidate=cand,comparator=comp,gig_margin=p['gig_margin'],
                code={f.as_posix():sha256(f) for f in sorted(Path('src/income_stream_forecaster').rglob('*.py'))},
                revised_tag_rule=cand)
    table,contrasts,moves = [],{},[]
    with with_seeds(*p['seeds']):
        for suite in ('standard','stress'):
            rows = collect(suite,models,counters[cand])
            with (out/f'windows_{suite}.csv').open('w',newline='',encoding='utf8') as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            masks = group_masks(rows)
            for lab in LABELS:
                for group in GROUPS:
                    for m in models:
                        table.append(dict(suite=suite,labels=lab,group=group,model=m,**stats(rows,masks[group],f'{lab}_{m}')))
                    contrasts[f'{suite}|{lab}|{group}|{cand}-{comp}'] = paired(rows,masks[group],f'{lab}_{cand}',f'{lab}_{comp}')
                    contrasts[f'{suite}|{lab}|{group}|{cand}-rate90'] = paired(rows,masks[group],f'{lab}_{cand}',f'{lab}_rate90')
                    contrasts[f'{suite}|{lab}|{group}|original-rate90'] = paired(rows,masks[group],f'{lab}_original',f'{lab}_rate90')
                    if comp != 'original':
                        contrasts[f'{suite}|{lab}|{group}|{cand}-original'] = paired(rows,masks[group],f'{lab}_{cand}',f'{lab}_original')
            moves += [dict(suite=suite,original_rule=a,revised_rule=b,windows=n) for (a,b),n in
                      sorted(migration([r['event_original'] for r in rows],[r['event_revised'] for r in rows]).items())]
    with (out/'comparison.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with (out/'tag_migration.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=list(moves[0]))
        w.writeheader()
        w.writerows(moves)
    key = lambda group,suite='standard',lab='true':f'{suite}|{lab}|{group}|{cand}-{comp}'
    meta['primary'] = contrasts[key('overall')]
    meta['gig_only'] = contrasts[key('gig_only')]
    meta['outcome'] = outcome(meta['primary']['ci'],meta['gig_only']['ci'],p['gig_margin'])
    meta['secondary_unflagged_salaried'] = dict(**contrasts[key('unflagged_salaried')],
                                                met=contrasts[key('unflagged_salaried')]['ci'][1]<0)
    meta['contrasts'] = contrasts
    meta['seconds'] = perf_counter()-start
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
    verify_document(p['document'],p['sha256'])
    verify_baseline()
    print(name,'primary',round(meta['primary']['delta'],2),np.round(meta['primary']['ci'],2).tolist(),
          'gig',np.round(meta['gig_only']['ci'],2).tolist(),meta['outcome']['conclusion'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
