"""Run from the project root with python run.py."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

from data import CONFIG, CUTS, Event, coverage, generate, fixtures
from forecast import identify, snapshot, predict
from evaluate import windows, extraction, calibrate, scores, bounds, bootstrap

OUT = Path('results')
MODELS = ['last30','rate90','stream','oracle_stream']


def collect(group,suite,people):
    rows = []
    counts = {c:np.zeros(9,dtype=np.int64) for c in ('all','salary','gig','mixed','short')}
    for person in people:
        sample = generate(person,suite)
        for row in windows(sample,CUTS[group]):
            rows.append(dict(person=person,**row))
        if group=='test':
            _,start,gaps,events,labels = sample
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
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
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
    ratios = {key:extraction_stats(value) for key,value in counts.items()}
    for r in rows:
        add_bounds(r,offsets)
    export(suite+'.csv',rows)
    return results,dict(delta=delta.mean(),ci=[lo,hi],extraction=ratios)


def extraction_stats(counts):
    ratios = {}
    for name,(hits,found,true) in zip(['transactions','dollars','pairs'],counts.reshape(3,3)):
        ratios[name] = dict(precision=float(hits/found) if found else None,
                            recall=float(hits/true) if true else None,
                            counts=[int(hits),int(found),int(true)])
    return ratios


def add_bounds(r,offsets):
    preds = r.pop('pred',[None]*4)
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
                reason = 'counted as '+identify(r) if identify(r) else 'excluded as own transfer'
                lines.append(f'- Day {r.day} · {r.description} · ${r.amount/100:,.2f} · {reason}')
        actual = sum(r.amount for r in events if cut<r.day<=cut+30 and r.uid!='transfer')/100
        lines += ['',f'Following 30 days · **${actual:,.2f}** observed.']
    lines += ['', 'The scheduled day 187 deposit did not arrive. The model continues projecting payroll until its inactivity cutoff. One missed deposit cannot establish job loss.']
    (OUT/'replay.md').write_text('\n'.join(lines),encoding='utf8')


def main():
    start = perf_counter()
    digest = hashlib.sha256(Path('data.py').read_bytes()).hexdigest()
    if digest != Path('generator.sha256').read_text().strip().lower():
        raise ValueError('Generator changed. Review and version the simulation before scoring.')
    subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
    OUT.mkdir(exist_ok=True)
    meta = dict(config=CONFIG,cuts=CUTS,generator=digest,fixture_rows=len(fixtures()),
                code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.py')})
    dev = CONFIG['development_end']
    cal = CONFIG['calibration_end']
    _,y,p = arrays(collect('dev','standard',range(dev))[0])
    dev_mae = abs(p-y).mean(axis=1)
    base = int(dev_mae[:2].argmin())
    _,y,p = arrays(collect('calibration','standard',range(dev,cal))[0])
    offsets = [calibrate(y,v) for v in p]
    meta.update(baseline=MODELS[base],dev_mae=dict(zip(MODELS,dev_mae)),
                offsets={m:o.tolist() for m,o in zip(MODELS,offsets)})
    table = []
    for suite in ['standard','stress']:
        rows,counts = collect('test',suite,range(cal,CONFIG['consumers']))
        stats,summary = report(suite,rows,counts,offsets,base)
        table.extend(stats)
        meta[suite] = summary
        print(suite,summary['delta'],summary['ci'],flush=True)
    export('metrics.csv',table)
    meta['decision'] = 'stream' if meta['stress']['ci'][1]<0 else MODELS[base]
    replay(offsets[2])
    meta['seconds'] = perf_counter()-start
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__=='__main__':
    main()

