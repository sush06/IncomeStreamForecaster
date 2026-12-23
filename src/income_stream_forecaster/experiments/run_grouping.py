"""Development comparison only. Run with --reuse only after preparing link_inputs."""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from income_stream_forecaster import data
from income_stream_forecaster import forecast
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.evaluation import metrics2a
from income_stream_forecaster.experiments import run_detection as previous
from income_stream_forecaster.evaluation.evaluate import bootstrap
from income_stream_forecaster.experiments.link_inputs import prepare, OUT
from income_stream_forecaster.classification.payer_link import resolve

METHODS = ('exact','fuzzy','tfidf','behavior','hybrid')


def assign(events,cut,days,flags):
    return [r for r in forecast.snapshot(events,cut,days)
            if r.amount>0 and flags[f'{r.account}:{r.uid}']]


def score_groups(groups):
    gold = {i:(person,payer) for i,(person,payer,_,_) in enumerate(groups)}
    pred = {i:(person,cluster) for i,(person,_,cluster,_) in enumerate(groups)}
    cents = {i:amount for i,(_,_,_,amount) in enumerate(groups)}
    return dict(pair_f1=metrics2a.pairwise(gold,pred)['f1'],
                bcubed_f1=metrics2a.bcubed(gold,pred)['f1'],
                rows=len(groups),**metrics2a.split_merge(gold,pred,cents))


def compare(rows,method,base):
    ids = [w['person'] for w in rows]
    errors = lambda m: np.array([abs(w[m]-w['actual']) for w in rows])
    d = errors(method)-errors(base)
    return dict(delta=float(d.mean()),ci=bootstrap(ids,d).tolist())


def suite_rows(suite,flags,baseline):
    rows,groups = [],defaultdict(list)
    for person in previous.split_people(2000)['test']:
        cohort,start,gaps,events,truth = data.generate(person,suite)
        last = {}
        for cut in previous.FORECAST_CUTS:
            days,status = data.coverage(cut,start,gaps)
            if status!='ok':
                continue
            deposits = assign(events,cut,days,flags[f'{suite}-{person}'])
            w = dict(suite=suite,person=person,cut=cut,cohort=cohort)
            for method in METHODS:
                clusters = resolve(deposits,method)
                pairs = list(zip(deposits,clusters,strict=True))
                rate,stream = forecast2.predict(pairs,cut,days,'calendar')
                w[method] = stream/100
                w['rate90'] = rate/100
                last[method] = [(person,truth[r.account,r.uid],c,r.amount)
                                for r,c in pairs if (r.account,r.uid) in truth]
            # The generator has unique final events. Compare actuals and both baselines.
            w['actual'] = sum(r.amount for r in events if cut<r.day<=cut+30
                              and (r.account,r.uid) in truth)/100
            old = baseline.pop((suite,person,cut))
            for field,original in [('actual','actual'),('rate90','behavior_rate90'),('exact','behavior_calendar')]:
                if w[field]!=float(old[original]):
                    raise ValueError((field,person,cut,w[field],old[original]))
            rows.append(w)
        for method,items in last.items():
            groups[method].extend(items)
    return rows,groups


def main(reuse=False):
    if previous.verify_protected():
        raise ValueError('Protected files changed')
    if not reuse:
        prepare()
    flags = json.loads((OUT/'detections.json').read_text())
    with open('results/detection/windows.csv',newline='') as f:
        baseline = {(r['suite'],int(r['person']),int(r['cut'])):r for r in csv.DictReader(f)}
    results,windows = {},[]
    lines = ['# Payer grouping on synthetic development histories','',
             'The classifier is fixed at the Income detection behavioral LightGBM threshold of 0.95. '
             'All forecast windows reproduce the prior exact-template and 90-day baselines. '
             'Clustering scores use the last eligible snapshot per consumer and only correctly detected earnings. '
             'Forecasts include false positives. Dollar split and merge rates measure dollars outside the largest matching group.',
             '', 'Differences are method minus exact calendar MAE with paired 95% intervals from 2,000 consumer bootstrap draws. Negative favors the method.']
    for suite in previous.SUITES:
        rows,groups = suite_rows(suite,flags,baseline)
        windows.extend(rows)
        stats = {}
        lines += ['',f'## {suite.title()} · {len(rows):,} windows','',
                  '| Method | Pair F1 | B³ F1 | Split | Merge | MAE | Difference [95% CI] |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for m in METHODS+('rate90',):
            mae = float(np.mean([abs(w[m]-w['actual']) for w in rows]))
            delta = compare(rows,m,'exact')
            stats[m] = dict(mae=mae,vs_exact=delta,vs_rate90=compare(rows,m,'rate90'))
            metrics = '— | — | — | —'
            if m in METHODS:
                g = score_groups(groups[m])
                stats[m]['grouping'] = g
                metrics = f"{g['pair_f1']:.3f} | {g['bcubed_f1']:.3f} | {g['split_rate']:.2%} | {g['merge_rate']:.2%}"
            lo,hi = delta['ci']
            lines.append(f"| {m} | {metrics} | ${mae:,.2f} | {delta['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        results[suite] = dict(windows=len(rows),methods=stats)
        print(suite,stats['hybrid'],flush=True)
    if baseline or previous.verify_protected():
        raise ValueError('Benchmark comparison incomplete')
    with (OUT/'windows.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(windows[0]))
        writer.writeheader()
        writer.writerows(windows)
    lines += ['', '## Scope','',
              'Fuzzy and character TF-IDF compare normalized text. Behavior uses amounts and timing. Hybrid combines name similarity with behavioral evidence and requires agreement across all merged pairs. All merges start from indivisible normalized templates. The generator reuses a few names and regular schedules. The same development IDs were inspected previously. Intervals describe this experiment only. Keep rate90 as comparator pending independent testing.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true',help='Use local development detections from link_inputs.py')
    main(parser.parse_args().reuse)
