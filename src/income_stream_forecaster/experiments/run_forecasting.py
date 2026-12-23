"""Calendar comparative benchmark. Run from the project root: python -m income_stream_forecaster.experiments.run_forecasting

Baseline files are read, never written. Outputs go to results/forecasting/.

Pre-specified before any Calendar result was seen:
- decay is chosen on development consumers only (0..5999, development cutoffs,
  standard suite, true labels), by lowest MAE over DECAYS
- every comparison uses identical eligible windows (status 'ok', 30 observed days)
- event groups are fixed from visibility-corrected tags under the ORIGINAL rule.
  Interruptions are retrospective proxies built from future data
- decision for this increment (standard suite, true labels, consumer-cluster
  bootstrap): advance the most complete variant whose overall and unflagged-
  salaried MAE differences versus the original both have a 95% upper bound below
  zero and whose gig-only upper bound is below +GIG_MARGIN dollars per window
- the stress suite is descriptive only, because its failures were inspected

Amended after the first run (disclosed in the report): the rule above never
compared decay with the 40-day cliff, which the task requires to be decided on
development data. dev_gate now keeps a cumulative step only if it lowers
development true-label MAE versus the previous step, and the decision is
restricted to that variant. The original rule's output is still recorded as
decision_prespecified.
"""
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np

from income_stream_forecaster.data import CONFIG, CUTS, generate
from income_stream_forecaster.forecast import identify, snapshot
from income_stream_forecaster.evaluation.evaluate import windows, bootstrap
from income_stream_forecaster.evaluation.diagnose import tags
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.forecasting.forecast2 import VARIANTS, counter, fit, predict

OUT = Path('results/forecasting')
DECAYS = (.25,.5,.75)
GIG_MARGIN = 25.0
LABELS = ('true','inferred')
GROUPS = ('overall','interruption','unflagged_salaried','gig_only')
BASELINE_KEYS = dict(true_rate90=3,true_original=4,inferred_rate90=1,inferred_original=2)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_baseline():
    """Generator, Baseline results and the preserved baseline must be byte-identical."""
    for manifest,root in ((Path('checksums/benchmark.sha256'),Path('.')),
                          (Path('baseline/original/MANIFEST.sha256'),Path('baseline/original'))):
        for line in manifest.read_text().splitlines():
            digest,name = line.split(maxsplit=1)
            if sha256(root/name.lstrip('*')) != digest:
                raise SystemExit(f'Baseline file changed: {root/name}')
    if sha256('src/income_stream_forecaster/data.py') != Path('generator.sha256').read_text().strip().lower():
        raise SystemExit('Generator changed.')


def dev_gate(dev_mae):
    """Walk the cumulative variants; keep each step only if it lowers development MAE."""
    kept = 'original'
    for variant in VARIANTS[1:]:
        if dev_mae[variant] >= dev_mae[kept]:
            break
        kept = variant
    return kept


def decide(contrasts, allowed=None):
    for variant in ('decay','tolerant','calendar'):
        if allowed is not None and variant!=allowed:
            continue
        c = {g:contrasts.get(('standard','true',g,variant)) for g in ('overall','unflagged_salaried','gig_only')}
        if all(c.values()) and c['overall']['ci'][1]<0 and c['unflagged_salaried']['ci'][1]<0 \
                and c['gig_only']['ci'][1]<GIG_MARGIN:
            return variant
    return 'original'


def group_masks(rows):
    event = np.array([r['event_original'] for r in rows])
    cohort = np.array([r['cohort'] for r in rows])
    return dict(overall=np.ones(len(rows),bool), interruption=event=='interruption',
                unflagged_salaried=(event=='clean')&(cohort=='salary'), gig_only=cohort=='gig')


def migration(before, after):
    return dict(Counter(zip(before,after)))


def score_window(sample, person, cut, days, actual, decays, baseline_pred=None, with_tags=False):
    cohort,start,gaps,events,labels = sample
    rows = snapshot(events,cut,days)
    out = dict(person=person,cut=cut,cohort=cohort,days=days,actual=actual)
    for lab in LABELS:
        pairs = [(r,labels.get((r.account,r.uid)) if lab=='true' else identify(r)) for r in rows]
        for variant in VARIANTS:
            for d in (decays if variant=='decay' else (None,)):
                rate,stream = predict(pairs,cut,days,variant,decay=d)
                name = f'{lab}_{variant}' if variant!='decay' or len(decays)==1 else f'{lab}_decay_{d}'
                out[name] = stream/100
        out[f'{lab}_rate90'] = rate/100
    if baseline_pred is not None:
        # Forecasting code must reproduce the five-model Baseline comparator exactly.
        for key,i in BASELINE_KEYS.items():
            assert out[key]==baseline_pred[i], (person,cut,key)
    if with_tags:
        t0 = tags(events,labels,cut,days)
        t1 = tags(events,labels,cut,days,counter=counter('tolerant'))
        assert t0['actual_true']==round(actual*100)
        out.update(event_original=t0['event'],event_revised=t1['event'])
    return out


def collect(group, suite, people, decays, with_tags):
    rows = []
    for person in people:
        sample = generate(person,suite)
        for w in windows(sample,CUTS[group]):
            if w['status']=='ok':
                rows.append(score_window(sample,person,w['cut'],w['days'],w['actual'],decays,
                                         w['pred'],with_tags))
    return rows


def stats(rows, mask, model):
    ids = np.array([r['person'] for r in rows])[mask]
    actual = np.array([r['actual'] for r in rows])[mask]
    pred = np.array([r[model] for r in rows])[mask]
    return dict(windows=int(mask.sum()),consumers=len(set(ids)),mae=float(abs(pred-actual).mean()),
                bias=float((pred-actual).mean()),mean_actual=float(actual.mean()))


def paired(rows, mask, new, old):
    ids = np.array([r['person'] for r in rows])[mask]
    actual = np.array([r['actual'] for r in rows])[mask]
    d = abs(np.array([r[new] for r in rows])[mask]-actual)-abs(np.array([r[old] for r in rows])[mask]-actual)
    return dict(delta=float(d.mean()),ci=bootstrap(ids,d).tolist(),windows=int(mask.sum()),
                consumers=len(set(ids)),changed=int((d!=0).sum()))


def export(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def baseline_tag_recheck(suite, rows):
    """Baseline tags (pre-fix diagnostics) versus visibility-corrected tags, same rule."""
    with Path(f'results/{suite}.csv').open(newline='') as f:
        old = {(int(r['person']),int(r['cut'])):r['event'] for r in csv.DictReader(f) if r['status']=='ok'}
    assert len(old)==len(rows)
    before = [old[r['person'],r['cut']] for r in rows]
    return migration(before,[r['event_original'] for r in rows])


def failures(rows, suite, n):
    """Largest regressions of the final variant against the original, true labels."""
    err = lambda r,m: abs(r[m]-r['actual'])
    worst = sorted(rows,key=lambda r:err(r,'true_original')-err(r,'true_decay'))[:n]
    lines = []
    for r in worst:
        cohort,start,gaps,events,labels = generate(r['person'],suite)
        lines += ['',f"### {suite} · consumer {r['person']} · cutoff day {r['cut']} · {r['cohort']} · "
                  f"original-rule event: {r['event_original']}",'',
                  f"Actual ${r['actual']:,.2f} · original ${r['true_original']:,.2f} · "
                  f"calendar ${r['true_calendar']:,.2f} · tolerant ${r['true_tolerant']:,.2f} · "
                  f"decay ${r['true_decay']:,.2f}",'']
        visible = snapshot(events,r['cut'],r['days'])
        for payer in sorted({labels[k] for k in labels}):
            days = [x.day for x in visible if labels.get((x.account,x.uid))==payer and x.day>r['cut']-180]
            future = [x.day for x in events if labels.get((x.account,x.uid))==payer and r['cut']<x.day<=r['cut']+30]
            if not days and not future:
                continue
            fits = {v:fit(days,r['cut'],v) for v in ('original','calendar','tolerant')}
            lines.append(f"- {payer}: last visible deposit day {days[-1] if days else '—'}, "
                         f"{len(future)} deposits in the horizon; "+'; '.join(
                             f"{v}: {f.count if f else 'none'}"+(f" ({f.cadence}, missed {f.missed})" if f and f.missed is not None else '')
                             for v,f in fits.items()))
    return lines


def table_md(header, body):
    out = ['| '+' | '.join(header)+' |','|'+'|'.join('---:' if i else '---' for i in range(len(header)))+'|']
    return out+['| '+' | '.join(str(c) for c in row)+' |' for row in body]


def money(x):
    return f'{x:+,.2f}' if x<0 or x>0 else '0.00'


def main():
    start = perf_counter()
    verify_baseline()
    subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(config=CONFIG,cuts=CUTS,decays=DECAYS,gig_margin=GIG_MARGIN,
                code={p.as_posix():sha256(p) for p in sorted(Path('src/income_stream_forecaster').rglob('*.py'))})

    dev = collect('dev','standard',range(CONFIG['development_end']),DECAYS,False)
    dev_table = []
    for lab in LABELS:
        for model in [f'{lab}_rate90']+[f'{lab}_{v}' for v in VARIANTS if v!='decay']+[f'{lab}_decay_{d}' for d in DECAYS]:
            dev_table.append(dict(labels=lab,model=model,**stats(dev,np.ones(len(dev),bool),model)))
    export('dev_selection.csv',dev_table)
    true_decay = {d:next(r['mae'] for r in dev_table if r['model']==f'true_decay_{d}') for d in DECAYS}
    decay = min(DECAYS,key=lambda d:(true_decay[d],d))
    meta.update(selected_decay=decay,dev_true_decay_mae=true_decay,
                dev_windows=len(dev),dev_consumers=len({r['person'] for r in dev}))
    print('dev decay MAE',{d:round(m,2) for d,m in true_decay.items()},'selected',decay,flush=True)

    comparison,contrasts,revised,migrations,recheck = [],{},[],[],{}
    report_rows = {}
    for suite in ('standard','stress'):
        rows = collect('test',suite,range(CONFIG['calibration_end'],CONFIG['consumers']),(decay,),True)
        export(f'windows_{suite}.csv',rows)
        report_rows[suite] = rows
        recheck[suite] = baseline_tag_recheck(suite,rows)
        migrations += [dict(suite=suite,original_rule=a,revised_rule=b,windows=n)
                       for (a,b),n in sorted(migration([r['event_original'] for r in rows],
                                                       [r['event_revised'] for r in rows]).items())]
        masks = group_masks(rows)
        for lab in LABELS:
            for group,mask in masks.items():
                for model in [f'{lab}_rate90']+[f'{lab}_{v}' for v in VARIANTS]:
                    comparison.append(dict(suite=suite,labels=lab,group=group,model=model,**stats(rows,mask,model)))
                for i,variant in enumerate(VARIANTS[1:],1):
                    c = paired(rows,mask,f'{lab}_{variant}',f'{lab}_original')
                    contrasts[suite,lab,group,variant] = c
                    step = paired(rows,mask,f'{lab}_{variant}',f'{lab}_{VARIANTS[i-1]}')
                    contrasts[suite,lab,group,variant+'_step'] = step
            # Revised-rule event groups, shown separately and never used for the decision.
            event = np.array([r['event_revised'] for r in rows])
            for name in ('clean','interruption','missed','partial','bonus'):
                mask = event==name
                if mask.any():
                    revised.append(dict(suite=suite,labels=lab,event_revised=name,
                                        original=stats(rows,mask,f'{lab}_original')['mae'],
                                        **paired(rows,mask,f'{lab}_decay',f'{lab}_original')))
        print(suite,'overall true decay-original',round(contrasts[suite,'true','overall','decay']['delta'],2),
              np.round(contrasts[suite,'true','overall','decay']['ci'],2).tolist(),flush=True)
    export('comparison.csv',comparison)
    export('contrasts.csv',[dict(suite=s,labels=l,group=g,contrast=(v[:-5]+' - previous variant') if v.endswith('_step')
                                 else v+' - original',**c) for (s,l,g,v),c in contrasts.items()])
    export('revised_tag_groups.csv',revised)
    export('tag_migration.csv',migrations)
    export('baseline_tag_recheck.csv',[dict(suite=s,baseline_tag=a,corrected_tag=b,windows=n)
                                     for s,m in recheck.items() for (a,b),n in sorted(m.items())])
    dev_mae = {v:next(r['mae'] for r in dev_table if r['model']==(f'true_{v}' if v!='decay' else f'true_decay_{decay}'))
               for v in VARIANTS}
    gated = dev_gate(dev_mae)
    decision = decide(contrasts,allowed=gated)
    meta.update(decision=decision,decision_prespecified=decide(contrasts),dev_gated_variant=gated,dev_true_mae=dev_mae,baseline_tag_changes={s:sum(n for (a,b),n in m.items() if a!=b) for s,m in recheck.items()},
                contrasts={'|'.join(k):v for k,v in contrasts.items()})

    lines = ['# Calendar results','',f'Generated by `python -m income_stream_forecaster.experiments.run_forecasting`. Selected decay on development data: **{decay}**. '
             f'Development gate keeps: **{gated}** (true-label dev MAE '+', '.join(f'{v} {m:,.2f}' for v,m in dev_mae.items())+'). '
             f'Decision: **{decision}** (the first, pre-specified rule, which skipped the development comparison with the cliff, gave {decide(contrasts)}).','','## True labels, MAE difference versus the original schedule (95% consumer-cluster bootstrap)','']
    for suite in ('standard','stress'):
        body = []
        for group in GROUPS:
            base = next(r for r in comparison if (r['suite'],r['labels'],r['group'],r['model'])==(suite,'true',group,'true_original'))
            for variant in VARIANTS[1:]:
                c = contrasts[suite,'true',group,variant]
                m = next(r for r in comparison if (r['suite'],r['labels'],r['group'],r['model'])==(suite,'true',group,f'true_{variant}'))
                body.append([group,variant,c['windows'],c['consumers'],f"{base['mae']:,.2f}",f"{m['mae']:,.2f}",
                             money(c['delta']),f"{money(c['ci'][0])} to {money(c['ci'][1])}",f"{m['bias']:+,.0f}"])
        lines += [f'### {suite}'+(' (descriptive only)' if suite=='stress' else ''),'']
        lines += table_md(['Group','Variant','Windows','Consumers','Original MAE','Variant MAE','Δ MAE','95% CI','Variant bias'],body)+['']
    lines += ['## Failure examples (largest true-label regressions, decay versus original)']
    lines += failures(report_rows['standard'],'standard',3)+failures(report_rows['stress'],'stress',1)
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    meta['seconds'] = perf_counter()-start
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
    verify_baseline()
    print('decision',decision,'seconds',round(meta['seconds']),flush=True)


if __name__=='__main__':
    main()
