"""Run from the project root with python run.py."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

from income_stream_forecaster.data import CONFIG, CUTS, Event, coverage, generate, fixtures
from income_stream_forecaster.forecast import explain, identify, snapshot, predict
from income_stream_forecaster.evaluation.evaluate import windows, extraction, calibrate, scores, bounds, bootstrap
from income_stream_forecaster.evaluation.diagnose import ORDER, tags

OUT = Path('results')
MODELS = ['last30','rate90','stream','oracle_rate90','oracle_stream']
# Paired MAE contrasts (first minus second). 'primary' is the pre-registered test.
CONTRASTS = dict(true_label_stream_vs_rate90=('oracle_stream','oracle_rate90'),
                 label_effect_rate90=('oracle_rate90','rate90'),
                 label_effect_stream=('oracle_stream','stream'))
DECISION_RULE = ('Adopt stream only if the upper 95% bootstrap endpoint of stress MAE(stream) '
                 'minus MAE(selected aggregate baseline) is below zero. Unchanged from Baseline.')


def decide(stress_ci,base):
    return 'stream' if stress_ci[1]<0 else base


def collect(group,suite,people):
    rows = []
    counts = {c:np.zeros(9,dtype=np.int64) for c in ('all','salary','gig','mixed','short')}
    for person in people:
        sample = generate(person,suite)
        _,start,gaps,events,labels = sample
        for row in windows(sample,CUTS[group]):
            if group=='test' and row['status']=='ok':
                row.update(tags(events,labels,row['cut'],row['days']))
            rows.append(dict(person=person,**row))
        if group=='test':
            cut = CUTS[group][-1]
            days,_ = coverage(cut,start,gaps)
            group_counts = extraction(snapshot(events,cut,days),labels)
            counts['all'] += group_counts
            counts[sample[0]] += group_counts
            if days<90:
                counts['short'] += group_counts
    return rows,counts


def arrays(rows):
    valid = [r for r in rows if r['status']=='ok']
    return (np.array([r['person'] for r in valid]),np.array([r['actual'] for r in valid]),
            np.array([r['pred'] for r in valid]).T)


def export(name,rows):
    with (OUT/name).open('w',newline='') as f:
        # Diagnostic tags exist only on scored windows, so take the union of keys.
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def report(suite,rows,counts,offsets,base):
    results = []
    for cohort in ('all','salary','gig','mixed','short'):
        part = [r for r in rows if cohort=='all' or r['cohort']==cohort
                or (cohort=='short' and r['days']<90)]
        ids,actual,preds = arrays(part)
        incomplete = sum(r['status']=='target' for r in part)
        abstained = sum(r['status']=='history' for r in part)
        for model,pred,offset in zip(MODELS,preds,offsets):
            stats = scores(ids,actual,pred,offset)
            results.append(dict(suite=suite,cohort=cohort,model=model,**stats,
                                sparse=stats['consumers']<100,incomplete=incomplete,
                                abstained=abstained,availability=sum('pred' in r for r in part)/len(part)))
    ids,actual,preds = arrays(rows)
    delta = abs(preds[2]-actual)-abs(preds[base]-actual)
    lo,hi = bootstrap(ids,delta)
    contrasts = {}
    for name,(a,b) in CONTRASTS.items():
        d = abs(preds[MODELS.index(a)]-actual)-abs(preds[MODELS.index(b)]-actual)
        contrasts[name] = dict(models=[a,b],delta=d.mean(),ci=bootstrap(ids,d).tolist())
    ratios = {key:extraction_stats(value) for key,value in counts.items()}
    attribution = attribute(suite,rows,preds,actual)
    for r in rows:
        add_bounds(r,offsets)
    export(suite+'.csv',rows)
    return results,attribution,dict(delta=delta.mean(),ci=[lo,hi],contrasts=contrasts,extraction=ratios)


def attribute(suite,rows,preds,actual):
    """Split absolute error by the income event that hit each target window."""
    valid = [r for r in rows if r['status']=='ok']
    events = np.array([r['event'] for r in valid])
    regular = np.array([r['actual_regular'] for r in valid])/100
    assert np.allclose([r['actual_true'] for r in valid],actual*100)
    out = []
    for model,pred in zip(MODELS,preds):
        error = abs(pred-actual)
        for event in ('all','clean')+ORDER:
            mask = np.ones(len(events),bool) if event=='all' else events==event
            out.append(dict(suite=suite,model=model,event=event,windows=int(mask.sum()),
                            window_share=mask.mean(),mae=error[mask].mean() if mask.any() else None,
                            error_share=error[mask].sum()/error.sum(),
                            mae_vs_regular_amounts=abs(pred-regular)[mask].mean() if mask.any() else None,
                            mean_actual=actual[mask].mean() if mask.any() else None))
    return out


def extraction_stats(counts):
    ratios = {}
    for name,(hits,found,true) in zip(['transactions','dollars','pairs'],counts.reshape(3,3)):
        ratios[name] = dict(precision=float(hits/found) if found else None,
                            recall=float(hits/true) if true else None,
                            counts=[int(hits),int(found),int(true)])
    return ratios


def add_bounds(r,offsets):
    preds = r.pop('pred',[None]*len(MODELS))
    r.setdefault('actual',None)
    for model,pred,offset in zip(MODELS,preds,offsets):
        r[model] = pred
        r[model+'_low'],r[model+'_high'] = (np.maximum(0,pred+offset)
                                             if pred is not None else (None,None))


def replay(offset):
    events = [Event('a',str(d),d,d,180000,'Payroll Atlas') for d in range(5,174,14)]
    events += [Event('a','gig-'+str(d),d,d,18000+d*21,'Payout Delivery') for d in range(2,215,9)]
    events += [Event('a','transfer',165,165,390000,'Transfer from savings')]
    events += [Event('a','resumed',201,201,180000,'Payroll Atlas')]
    lines = ['# Three events in one account','', 'Amounts in USD. History shows the latest 30 days.']
    for title,cut in [('Regular payday',145),('Savings transfer',165),('Missed payday',188)]:
        rows = snapshot(events,cut,cut)
        pred = predict([(r,identify(r)) for r in rows],cut,cut)[2]/100
        low,high = np.maximum(0,pred+offset)
        lines += ['',f'## {title} · day {cut}','',f'Forecast **${pred:,.2f}** · 80% range ${low:,.2f} to ${high:,.2f}','']
        for r in rows:
            if r.day>cut-30:
                lines.append(f'- Day {r.day} · {r.description} · ${r.amount/100:,.2f} · {explain(r)}')
        actual = sum(r.amount for r in events if cut<r.day<=cut+30 and r.uid!='transfer')/100
        lines += ['',f'Following 30 days · **${actual:,.2f}** observed.']
    lines += ['', 'The scheduled day 187 deposit did not arrive. The model continues projecting payroll until its inactivity cutoff. One missed deposit cannot establish job loss.']
    (OUT/'replay.md').write_text('\n'.join(lines),encoding='utf8')


def main():
    start = perf_counter()
    digest = hashlib.sha256(Path('src/income_stream_forecaster/data.py').read_bytes()).hexdigest()
    if digest != Path('generator.sha256').read_text().strip().lower():
        raise ValueError('Generator changed. Review and version the simulation before scoring.')
    subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(config=CONFIG,cuts=CUTS,generator=digest,fixture_rows=len(fixtures()),
                code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src/income_stream_forecaster').rglob('*.py')})
    dev = CONFIG['development_end']
    cal = CONFIG['calibration_end']
    _,y,p = arrays(collect('dev','standard',range(dev))[0])
    dev_mae = abs(p-y).mean(axis=1)
    base = int(dev_mae[:2].argmin())
    _,y,p = arrays(collect('calibration','standard',range(dev,cal))[0])
    offsets = [calibrate(y,v) for v in p]
    meta.update(baseline=MODELS[base],dev_mae=dict(zip(MODELS,dev_mae)),
                offsets={m:o.tolist() for m,o in zip(MODELS,offsets)})
    table,attributions = [],[]
    for suite in ['standard','stress']:
        rows,counts = collect('test',suite,range(cal,CONFIG['consumers']))
        stats,attribution,summary = report(suite,rows,counts,offsets,base)
        table.extend(stats)
        attributions.extend(attribution)
        meta[suite] = summary
        print(suite,'primary',round(summary['delta'],2),np.round(summary['ci'],2).tolist(),flush=True)
        for name,c in summary['contrasts'].items():
            print(suite,name,round(c['delta'],2),np.round(c['ci'],2).tolist(),flush=True)
    export('metrics.csv',table)
    export('error_attribution.csv',attributions)
    meta['decision_rule'] = DECISION_RULE
    meta['decision'] = decide(meta['stress']['ci'],MODELS[base])
    replay(offsets[2])
    meta['seconds'] = perf_counter()-start
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__=='__main__':
    main()

