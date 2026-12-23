"""Income detection development experiment: binary earned-income detection.

Run from the project root:  python -m income_stream_forecaster.experiments.run_detection   (about 12 minutes; --persons for a smaller run)

Development data only: the frozen generator's development consumers (numeric
person ids below 6000, both suites) and the Plaid development corpus. No
reserved or frozen evaluation data is read, and nothing here selects on one.
Outputs go to results/detection/. Protection manifests are verified before and
after; the run refuses to start if any protected file differs.

Declared before the run
  persons     PERSONS ids drawn without replacement from 0..5999 with SPLIT_SEED;
              60/20/20 train/validation/test. A numeric person keeps its split in
              BOTH suites, so standard and stress histories of one person never
              straddle splits.
  periods     each split scores rows whose available_on lies in its period:
              train 2024-01-01..2024-08-31, validation 2024-09-01..2024-12-31,
              test 2025-01-01..2025-06-30. Features may use earlier visible rows
              of the same consumer (as of each row's own date), never labels.
  thresholds  one per probabilistic candidate, maximizing earned-dollar F1 on
              validation rows (grid 0.05..0.95 by 0.01). The rule has none.
  selection   the development recommendation is the learned candidate with the
              highest mean of two VALIDATION earned-dollar F1 scores: all
              validation rows, and validation rows whose template is held out
              (see templates). Test numbers are reported, never used to choose.
  seeds       SPLIT_SEED, LightGBM random_state 7 (deterministic), bootstrap
              BOOT_SEED with BOOT_DRAWS consumer-cluster draws; forecasting
              contrasts use evaluate.bootstrap (seed 481), as in Stages 1 and 2B.
  forecasting test persons, cutoffs FORECAST_CUTS (30-day targets inside the test
              period), eligible windows from data.coverage status 'ok', identical
              for every labelling. rate90 and calendar (forecast2) use the same
              predicted labels; true labels are a diagnostic.
  templates   held-out-template diagnostic: H = inflow templates seen in training
              stress rows but never in training standard rows. Learned candidates
              are refitted without H rows (thresholds re-selected on validation
              rows outside H) and scored on validation and test rows inside and outside H.
              Their labels also feed a second forecasting pass on the same windows.

Amended after 100-person debug runs (disclosed in the report), before the full
run: (1) threshold ties go to the value nearest 0.5 (validation F1 was flat, and
'lowest on ties' picked the 0.05 grid edge); (2) the hybrid is the fixed mean
of the text and behavior probabilities. The first design, a booster stacked on
behavior, the rule flag and a consumer-cross-fitted text score, scored 0%
held-out-template recall in the debug run and is kept as hybrid_stacked.
Cross-fitting the text score by template family did not help (still 0%), and
neither did dropping the rule flag (validation held-out $ F1 0.44, against
0.98 for the fixed mean), in a 300-person check on VALIDATION rows only.
(3) selection adds the validation held-out-template slice, because all learned
candidates tied near 100% on ordinary validation rows.

The generator adapter
devcorpus.generator_rows emits full histories, so the first run trained and scored
inflows posted before observation started or on a gap day. This runner now keeps
only rows posted strictly after data.generate's start and not on a gap day, splits
that history at each gap by posted day, and computes im.features separately per
segment (features reset after a gap; a late revision posted before a gap stays
before it). The split, row identity and forecast lookup are unchanged; the
invariance check uses the same visibility rules. Models, thresholds grid and
selection rule are unchanged.
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from income_stream_forecaster.classification import annotation
from income_stream_forecaster import data
from income_stream_forecaster.classification import devcorpus
from income_stream_forecaster.evaluation import evaluate
from income_stream_forecaster import forecast
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.classification import income_models as im
from income_stream_forecaster import leakage
from income_stream_forecaster.evaluation import metrics2a
from income_stream_forecaster.classification import taxonomy

OUT = Path('results/detection')
SUITES = ('standard','stress')
SPLIT_SEED, BOOT_SEED, BOOT_DRAWS = 20261222, 20263, 1000
PERSONS = 2000
SHARES = (0.6,0.2,0.2)
PERIODS = {'train':('2024-01-01','2024-08-31'),'validation':('2024-09-01','2024-12-31'),
           'test':('2025-01-01','2025-06-30')}
FORECAST_CUTS = (366,396,426,456,486,516)
LEARNED = ('text','behavior','hybrid','hybrid_stacked')
NAMES = ('rule',)+LEARNED
MANIFESTS = (('checksums/benchmark.sha256','.'),('checksums/forecasting.sha256','.'),('checksums/corpus.sha256','.'),
             ('baseline/original/MANIFEST.sha256','baseline/original'))
INVARIANCE_PERSONS, INVARIANCE_CUTOFF = 12, '2025-03-01'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_protected():
    bad = []
    for manifest,root in MANIFESTS:
        for line in Path(manifest).read_text(encoding='utf8').splitlines():
            if line.strip():
                digest,name = line.split(maxsplit=1)
                p = Path(root)/name.lstrip('*')
                if not p.exists() or sha256(p) != digest.lower():
                    bad.append(f'{manifest}: {name.lstrip("*")}')
    if sha256('src/income_stream_forecaster/data.py') != Path('generator.sha256').read_text(encoding='utf8').split()[0].lower():
        bad.append('generator.sha256: data.py')
    return bad


def split_people(n, seed=SPLIT_SEED):
    if not 0 < n <= data.CONFIG['development_end']:
        raise ValueError('persons must be development ids below 6000')
    perm = np.random.default_rng(seed).permutation(data.CONFIG['development_end'])[:n]
    a, b = int(round(n*SHARES[0])), int(round(n*(SHARES[0]+SHARES[1])))
    return {'train':sorted(perm[:a].tolist()),'validation':sorted(perm[a:b].tolist()),'test':sorted(perm[b:].tolist())}


# ---- data ----

class Data:
    """Columnar store of featured inflows (one row per positive posted visible revision)."""
    COLS = ('person','suite','split','avail','desc','cents','y','gold','stream','consumer','account','uid','template')

    def __init__(self):
        self.c = {k:[] for k in self.COLS}
        self.X = []

    def add(self, rows, labels, person, suite, split, feats=None):
        gold = {(a.source_id,a.account_id,a.transaction_id):a for a in labels}
        feats = im.features(rows) if feats is None else feats
        for t in rows:
            f = feats.get(im.rkey(t))
            if f is None:
                continue
            g = gold[im.key(t)]
            for k,v in zip(self.COLS,(person,suite,split,t.available_on,t.description,t.amount_cents,
                                      im.earned_label(g.label),g.label,g.stream_id,t.consumer_id,t.account_subtype,
                                      t.transaction_id,im.stream_key(t.description))):
                self.c[k].append(v)
            self.X.append(f)

    def freeze(self):
        for k in self.COLS:
            self.c[k] = np.array(self.c[k],dtype=object if k in ('stream',) else None)
        self.X = np.asarray(self.X,dtype=float)
        self.n = len(self.X)
        return self

    def __getitem__(self, k):
        return self.c[k]

    def period(self, split):
        lo, hi = PERIODS[split]
        a = self.c['avail']
        return (self.c['split'] == split) & (a >= lo) & (a <= hi)


def gen_day(iso):
    """Generator day number (day 1 = 2024-01-01) of an ISO date."""
    return data.date.fromisoformat(iso).toordinal()-data.EPOCH


def segments(rows, start, gaps):
    """Observed history of one consumer, as consecutive segments.

    A row is visible only if it was POSTED strictly after the observation start and
    not on a gap day. Segments break at each gap after start, by posted day, so a
    late revision posted before a gap (even if available on or after it) stays in
    the segment before the gap. Row order inside a segment is the input order."""
    gapset = set(gaps)
    cuts = sorted(g for g in gapset if g > start)
    out = [[] for _ in range(len(cuts)+1)]
    for t in rows:
        day = gen_day(t.posted_on)
        if day <= start or day in gapset:
            continue
        out[bisect.bisect_left(cuts,day)].append(t)
    return [s for s in out if s]


def visible_features(rows, start, gaps):
    """im.features computed separately on each observed segment: state resets after every gap."""
    out = {}
    for seg in segments(rows,start,gaps):
        out.update(im.features(seg))
    return out


def visible_generator_rows(person, suite):
    """Income detection-only adapter over devcorpus.generator_rows (which emits full histories and is
    protected): the same Txn rows and labels, restricted to the observed history."""
    _, start, gaps, _, _ = data.generate(person,suite)
    rows, labels = devcorpus.generator_rows(person,suite)
    segs = segments(rows,start,gaps)
    return [t for s in segs for t in s], labels, start, gaps, segs


def build_generator(splits):
    d, t0 = Data(), time.perf_counter()
    excluded = Counter()
    for split,people in splits.items():
        for person in people:
            for suite in SUITES:
                _, start, gaps, _, _ = data.generate(person,suite)
                full, labels = devcorpus.generator_rows(person,suite)
                for t in full:
                    if t.amount_cents > 0 and t.status == 'posted':
                        day = gen_day(t.posted_on)
                        if day <= start:
                            excluded['pre_observation_inflows'] += 1
                        elif day in gaps:
                            excluded['gap_day_inflows'] += 1
                segs = segments(full,start,gaps)
                feats = {}
                for seg in segs:
                    feats.update(im.features(seg))
                d.add([t for s in segs for t in s],labels,person,suite,split,feats)
                excluded['segments'] += len(segs)
                excluded['consumers_with_gap_after_start'] += any(g > start for g in gaps)
    d.freeze()
    d.excluded = dict(excluded)
    return d, time.perf_counter()-t0


def audit_visibility(d):
    """Independently recompute each consumer's observation boundaries from data.generate and count
    featured rows (overall and inside each split's scored period) posted on or before start or on a gap day."""
    bounds, bad = {}, np.zeros(d.n,dtype=bool)
    for i in range(d.n):
        k = (d['suite'][i],int(d['person'][i]))
        if k not in bounds:
            _, start, gaps, events, _ = data.generate(k[1],k[0])
            bounds[k] = (start,set(gaps),{(e.account,e.uid):e.day for e in events})
        start, gaps, days = bounds[k]
        day = days[d['account'][i],d['uid'][i]]
        bad[i] = day <= start or day in gaps
    return {'featured_rows_ineligible':int(bad.sum()),
            **{f'{s}_targets_ineligible':int((bad & d.period(s)).sum()) for s in PERIODS}}


# ---- metrics ----

def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k/n
    den = 1+z*z/n
    mid, half = (p+z*z/(2*n))/den, z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [round(mid-half,4),round(mid+half,4)]


def scores(y, p, hat, cents):
    from sklearn.metrics import average_precision_score
    y, p, hat, w = np.asarray(y).astype(bool), np.asarray(p,float), np.asarray(hat).astype(bool), np.abs(np.asarray(cents,float))
    out = {'rows':int(len(y)),'positives':int(y.sum()),'positive_cents':int(w[y].sum())}
    for name,weight in (('transaction',np.ones(len(y))),('dollar',w)):
        tp, fp, fn = (float(weight[m].sum()) for m in (hat & y,hat & ~y,~hat & y))
        prec, rec = (tp/(tp+fp) if tp+fp else 0.0), (tp/(tp+fn) if tp+fn else 0.0)
        out[name] = {'precision':prec,'recall':rec,'f1':2*prec*rec/(prec+rec) if prec+rec else 0.0}
    out['transaction'].update(tp=int((hat & y).sum()),fp=int((hat & ~y).sum()),fn=int((~hat & y).sum()),
                              precision_ci=wilson(int((hat & y).sum()),int(hat.sum())),
                              recall_ci=wilson(int((hat & y).sum()),int(y.sum())))
    one_class = y.all() or not y.any()
    out['average_precision'] = None if one_class else float(average_precision_score(y,p))
    out['dollar_average_precision'] = None if one_class else float(average_precision_score(y,p,sample_weight=w))
    out['brier'] = metrics2a.brier(p.tolist(),y.astype(int).tolist())
    out['ece'] = metrics2a.ece(p.tolist(),y.astype(int).tolist())
    conf = np.maximum(p,1-p)
    correct = (hat == y)
    hi = conf >= 0.9
    out['confidence'] = {'share_at_least_0.9':float(hi.mean()) if len(y) else 0.0,
                         'accuracy_at_least_0.9':float(correct[hi].mean()) if hi.any() else None,
                         'accuracy_at_80pct_coverage':metrics2a.precision_at_coverage(conf.tolist(),correct.tolist(),0.8),
                         'aurc':metrics2a.aurc(conf.tolist(),correct.tolist())}
    return out


def person_counts(persons, y, hat, cents):
    """Per-person tp, fp, fn in rows and cents, for the consumer-cluster bootstrap."""
    ids, inv = np.unique(persons,return_inverse=True)
    y, hat, w = np.asarray(y).astype(bool), np.asarray(hat).astype(bool), np.abs(np.asarray(cents,float))
    out = {}
    for name,m in (('tp',hat & y),('fp',hat & ~y),('fn',~hat & y)):
        out[name] = np.bincount(inv,weights=m.astype(float),minlength=len(ids))
        out[name+'_c'] = np.bincount(inv,weights=w*m,minlength=len(ids))
    return ids, out


def _f1(W, c, suffix):
    tp, fp, fn = W@c['tp'+suffix], W@c['fp'+suffix], W@c['fn'+suffix]
    den = 2*tp+fp+fn
    return np.where(den > 0,2*tp/np.where(den > 0,den,1),0.0)


def bootstrap_f1(persons, y, hats, cents, baseline='rule', draws=BOOT_DRAWS, seed=BOOT_SEED):
    """95% intervals for transaction and dollar F1, and paired differences against the baseline."""
    counts = {n:person_counts(persons,y,h,cents)[1] for n,h in hats.items()}
    n = len(np.unique(persons))
    rng = np.random.default_rng(seed)
    W = np.zeros((draws,n))
    np.add.at(W,(np.repeat(np.arange(draws),n),rng.integers(0,n,draws*n)),1.0)
    q = lambda v:[round(float(x),4) for x in np.quantile(v,[.025,.975])]
    out = {}
    for name,c in counts.items():
        out[name] = {}
        for unit,suffix in (('transaction',''),('dollar','_c')):
            f = _f1(W,c,suffix)
            out[name][f'{unit}_f1_ci'] = q(f)
            if name != baseline and baseline in counts:
                out[name][f'{unit}_f1_minus_{baseline}_ci'] = q(f-_f1(W,counts[baseline],suffix))
    return out


def grouping(d, mask, hat, clusters):
    m = mask & (d['y'] == 1) & hat
    idx = np.flatnonzero(m)
    g = {int(i):d['stream'][i] for i in idx}
    p = {int(i):clusters[i] for i in idx}
    cents = {int(i):int(d['cents'][i]) for i in idx}
    consumer = {int(i):d['consumer'][i] for i in idx}
    sc = metrics2a.stream_count_error(g,p,consumer)
    return {'rows':len(idx),'bcubed':metrics2a.bcubed(g,p),'pairwise':metrics2a.pairwise(g,p),'ari':metrics2a.ari(g,p),
            'split_merge':metrics2a.split_merge(g,p,cents),'stream_count_error_mean':sc['mean'],
            'stream_count_error_mean_abs':sc['mean_abs']}


# ---- candidates ----

def fit_all(d, train, names=LEARNED):
    idx = np.flatnonzero(train)
    descs, X, y = d['desc'][idx].tolist(), d.X[idx], d['y'][idx].astype(int)
    groups, amounts = d['person'][idx], d['cents'][idx].tolist()
    models, fit_s = {'rule':im.Rule()}, {'rule':0.0}
    for name in names:
        models[name], fit_s[name] = im.fit_timed(name,descs,X,y,groups,amounts)
    return models, fit_s


def predict_all(models, d, mask):
    idx = np.flatnonzero(mask)
    descs, X, amounts = d['desc'][idx].tolist(), d.X[idx], d['cents'][idx].tolist()
    P, secs = {}, {}
    for name,m in models.items():
        start = time.perf_counter()
        p = np.full(d.n,np.nan)
        p[idx] = m.proba(descs,X,amounts)
        P[name], secs[name] = p, time.perf_counter()-start
    return P, secs, len(idx)


def thresholds_for(P, d, val):
    th = {'rule':0.5}
    for name in P:
        if name != 'rule':
            th[name] = im.select_threshold(P[name][val],d['y'][val],d['cents'][val])
    return th


def cluster_arrays(d, hats):
    """Predicted stream per row (namespaced by consumer) for each candidate."""
    rows = [im._Row(desc,c) for desc,c in zip(d['desc'],d['cents'])]
    out = {}
    for name,h in hats.items():
        cl = np.full(d.n,None,dtype=object)
        for i in np.flatnonzero(h):
            payer = forecast.identify(rows[i]) if name == 'rule' else im.stream_key(rows[i].description)
            cl[i] = f'{d["consumer"][i]}|{payer}'
        out[name] = cl
    return out


# ---- forecasting on matched windows ----

def forecast_windows(d, test_people, hats, clusters):
    """Per eligible window: actual, and rate90 and calendar for each labelling (true included)."""
    where = {(d['suite'][i],d['person'][i],d['account'][i],d['uid'][i]):i for i in np.flatnonzero(d['split'] == 'test')}
    out, sanity, missing = [], 0, 0
    for suite in SUITES:
        for person in test_people:
            cohort,start,gaps,events,truth = data.generate(person,suite)
            final = {}
            for e in sorted(events,key=lambda r:r.available):
                final[e.account,e.uid] = e
            for cut in FORECAST_CUTS:
                days,status = data.coverage(cut,start,gaps)
                if status != 'ok':
                    continue
                rows = forecast.snapshot(events,cut,days)
                missing += sum(r.amount > 0 and (suite,person,r.account,r.uid) not in where for r in rows)
                actual = sum(r.amount for r in final.values() if cut < r.day <= cut+30
                             and (r.account,r.uid) in truth and r.status == 'posted')
                w = {'suite':suite,'person':person,'cut':cut,'cohort':cohort,'days':days,'actual':actual/100}
                labelled = {'true':lambda r:truth.get((r.account,r.uid))}
                for name in NAMES:
                    def payer(r, name=name):
                        i = where.get((suite,person,r.account,r.uid))
                        return clusters[name][i] if i is not None and hats[name][i] else None
                    labelled[name] = payer
                for name,fn in labelled.items():
                    pairs = [(r,fn(r)) for r in rows]
                    rate,cal = forecast2.predict(pairs,cut,days,'calendar')
                    w[f'{name}_rate90'], w[f'{name}_calendar'] = rate/100, cal/100
                baseline = forecast.predict([(r,forecast.identify(r)) for r in rows],cut,days)[1]
                sanity += baseline != round(w['rule_rate90']*100)
                out.append(w)
    return out, sanity, missing


def forecast_summary(windows):
    out = {}
    for suite in SUITES:
        ws = [w for w in windows if w['suite'] == suite]
        ids = np.array([w['person'] for w in ws])
        act = np.array([w['actual'] for w in ws])
        err = lambda m:np.abs(np.array([w[m] for w in ws])-act)
        s = {'windows':len(ws),'consumers':len(set(ids.tolist())),'mean_actual':float(act.mean()),'methods':{},
             'calendar_minus_rate90':{},'label_gap':{},'versus_rule_rate90':{}}
        for name in ('true',)+NAMES:
            for method in ('rate90','calendar'):
                m = f'{name}_{method}'
                pred = np.array([w[m] for w in ws])
                s['methods'][m] = {'mae':float(err(m).mean()),'bias':float((pred-act).mean())}
            delta = err(f'{name}_calendar')-err(f'{name}_rate90')
            s['calendar_minus_rate90'][name] = {'delta':float(delta.mean()),'ci':evaluate.bootstrap(ids,delta).tolist()}
            if name != 'true':
                for method in ('rate90','calendar'):
                    gap = err(f'{name}_{method}')-err(f'true_{method}')
                    s['label_gap'][f'{name}_{method}'] = {'gap':float(gap.mean()),'ci':evaluate.bootstrap(ids,gap).tolist()}
                    if name != 'rule' or method != 'rate90':
                        dv = err(f'{name}_{method}')-err('rule_rate90')
                        s['versus_rule_rate90'][f'{name}_{method}'] = {'delta':float(dv.mean()),
                                                                     'ci':evaluate.bootstrap(ids,dv).tolist()}
        # Share of the rule's label gap that a candidate closes, per forecasting method (Forecasting criterion: >= 0.5).
        s['share_of_rule_gap_closed'] = {}
        for method in ('rate90','calendar'):
            base = s['label_gap'][f'rule_{method}']['gap']
            s['share_of_rule_gap_closed'][method] = {
                n:((base-s['label_gap'][f'{n}_{method}']['gap'])/base if base > 0 else None) for n in LEARNED}
        out[suite] = s
    return out


# ---- diagnostics ----

def invariance_check(models, people):
    """Change every row available after the cutoff (and add rows); earlier features and probabilities must not move."""
    checked = changed = 0
    for person in people:
        rows, _, start, gaps, _ = visible_generator_rows(person,'stress')
        alt = [t._replace(description='ALTERED '+t.description,amount_cents=t.amount_cents*3)
               if t.available_on > INVARIANCE_CUTOFF else t for t in rows]
        alt.append(rows[-1]._replace(transaction_id='new-future',available_on='2025-06-01',posted_on='2025-06-01',
                                     amount_cents=987654,description='NEW FUTURE PAYER'))
        fa, fb = visible_features(rows,start,gaps), visible_features(alt,start,gaps)
        early = [t for t in rows if t.available_on <= INVARIANCE_CUTOFF and im.rkey(t) in fa]
        X1 = np.array([fa[im.rkey(t)] for t in early])
        X2 = np.array([fb[im.rkey(t)] for t in early])
        descs, amounts = [t.description for t in early], [t.amount_cents for t in early]
        same = np.array_equal(np.nan_to_num(X1,nan=-9e9),np.nan_to_num(X2,nan=-9e9))
        for m in models.values():
            same &= np.array_equal(m.proba(descs,X1,amounts),m.proba(descs,X2,amounts))
        checked += len(early)
        changed += not same
    return {'persons':len(people),'cutoff':INVARIANCE_CUTOFF,'rows_checked':checked,'persons_with_changes':changed}


def overlap(d, splits):
    sets = {s:set(p) for s,p in splits.items()}
    pairs = [('train','validation'),('train','test'),('validation','test')]
    period = {s:d.period(s) for s in PERIODS}
    temps = {s:set(d['template'][period[s]].tolist()) for s in PERIODS}
    payers = {s:{leakage.canonical_payer(x.rsplit(':',1)[0]) for x in d['stream'][period[s]] if x} for s in PERIODS}
    consumers = {s:set(d['consumer'][d['split'] == s].tolist()) for s in PERIODS}
    seen = np.array([t in temps['train'] for t in d['template'][period['test']]])
    fam = leakage.families(temps['train']|temps['test'])
    return {'persons':{f'{a}&{b}':len(sets[a]&sets[b]) for a,b in pairs},
            'consumers':{f'{a}&{b}':len(consumers[a]&consumers[b]) for a,b in pairs},
            'payers':{s:len(v) for s,v in payers.items()} | {f'{a}&{b}':len(payers[a]&payers[b]) for a,b in pairs},
            'templates':{s:len(v) for s,v in temps.items()} | {f'{a}&{b}':len(temps[a]&temps[b]) for a,b in pairs},
            'template_families_train&test':len({fam[t] for t in temps['train']}&{fam[t] for t in temps['test']}),
            'test_rows_with_template_seen_in_training':float(seen.mean()) if len(seen) else None}


def held_out_templates(d, train, val, test):
    std = set(d['template'][train & (d['suite'] == 'standard')].tolist())
    return sorted(set(d['template'][train & (d['suite'] == 'stress')].tolist())-std)


def template_diagnostic(d, train, val, test, H):
    Hs = set(H)
    inH = np.array([t in Hs for t in d['template']],dtype=bool)
    models, _ = fit_all(d,train & ~inH)
    # Every row of validation and test persons: forecasting needs their whole observed history.
    P, _, _ = predict_all(models,d,np.isin(d['split'],['validation','test']))
    th = thresholds_for(P,d,val & ~inH)
    out = {'held_out_templates':H,'thresholds':th}
    for sl,m in (('held_out',test & inH),('seen',test & ~inH),('validation_held_out',val & inH)):
        out[sl] = {n:scores(d['y'][m],P[n][m],P[n][m] >= th[n],d['cents'][m]) for n in NAMES}
        out[sl]['rows_by_gold_label'] = dict(Counter(d['gold'][m].tolist()))
    return out, P, th, inH


def plaid_check(models, th):
    c = devcorpus.load_corpus('dev_corpus')
    rows = c['transactions']
    gold = {(a.source_id,a.account_id,a.transaction_id):a for a in c['labels']}
    feats = im.features(rows)
    trained = {'payroll','gig_payout','transfer_own_account','refund_return','loan_credit_proceeds','reversal_correction'}
    out = {'unsupported_gold_labels':{},'populations':{}}
    examples = []
    for pop in ('consumer','business'):
        keep = [t for t in rows if c['sources'][t.source_id].population == pop and im.key(t) in gold and im.rkey(t) in feats]
        labels = [gold[im.key(t)] for t in keep]
        X = np.array([feats[im.rkey(t)] for t in keep])
        descs, amounts = [t.description for t in keep], [t.amount_cents for t in keep]
        y = np.array([im.earned_label(a.label) for a in labels])
        amb = np.array([a.label == 'ambiguous' for a in labels])
        high = np.array([a.confidence == 'high' for a in labels])
        res = {'labelled_inflows':len(keep),'ambiguous':int(amb.sum()),'by_confidence':dict(Counter(a.confidence for a in labels)),
               'by_evidence':dict(Counter(a.evidence for a in labels)),'annotators':sorted({a.annotator for a in labels}),
               'candidates':{}}
        for name,m in models.items():
            p = m.proba(descs,X,amounts)
            hat = p >= th[name]
            r = {'resolvable':scores(y[~amb],p[~amb],hat[~amb],np.array(amounts)[~amb]) if (~amb).any() else None,
                 'ambiguous_predicted_earned':int(hat[amb].sum()),
                 'predicted_earned_by_gold_label':{}}
            if (~amb & high).any():
                k = ~amb & high
                r['resolvable_high_confidence'] = scores(y[k],p[k],hat[k],np.array(amounts)[k])
            for lab in sorted({a.label for a in labels}):
                k = np.array([a.label == lab for a in labels])
                r['predicted_earned_by_gold_label'][lab] = [int(hat[k].sum()),int(k.sum())]
            res['candidates'][name] = r
            if name == 'hybrid':
                for i in np.flatnonzero(hat != (y == 1)):
                    if not amb[i]:
                        examples.append({'population':pop,'description':descs[i],'amount':amounts[i]/100,
                                         'gold':labels[i].label,'p_earned':round(float(p[i]),3)})
        out['populations'][pop] = res
        for lab,n in Counter(a.label for a in labels).items():
            if lab not in trained:
                out['unsupported_gold_labels'][f'{pop}:{lab}'] = n
    out['failure_examples'] = sorted(examples,key=lambda e:-abs(e['p_earned']-0.5))[:12]
    out['unsupported_taxonomy_labels'] = sorted(set(taxonomy.LABELS)-trained)
    return out


def failures(d, mask, P, th, name, n=8):
    idx = np.flatnonzero(mask)
    p, y = P[name][idx], d['y'][idx]
    hat = p >= th[name]
    col = {f:im.FEATURES.index(f) for f in ('prior_same','median_gap','mirror_outflow','exact_amount_share')}
    def ex(i):
        j = idx[i]
        return {'suite':d['suite'][j],'description':d['desc'][j],'amount':d['cents'][j]/100,'gold':d['gold'][j],
                'p_earned':round(float(p[i]),3),**{f:(None if np.isnan(d.X[j,c]) else round(float(d.X[j,c]),3))
                                                    for f,c in col.items()}}
    fp = [i for i in np.argsort(-p) if hat[i] and not y[i]][:n]
    fn = [i for i in np.argsort(p) if not hat[i] and y[i]][:n]
    by = Counter((d['gold'][idx[i]],d['template'][idx[i]],'fp' if hat[i] else 'fn') for i in np.flatnonzero(hat != (y == 1)))
    return {'false_positives':[ex(i) for i in fp],'false_negatives':[ex(i) for i in fn],
            'errors_by_gold_label_and_template':[{'gold':g,'template':t,'kind':k,'rows':c} for (g,t,k),c in by.most_common(10)]}


# ---- output ----

def rnd(x, k=4):
    if isinstance(x,float):
        return round(x,k)
    if isinstance(x,dict):
        return {a:rnd(b,k) for a,b in x.items()}
    if isinstance(x,(list,tuple)):
        return [rnd(b,k) for b in x]
    if isinstance(x,(np.integer,)):
        return int(x)
    if isinstance(x,(np.floating,)):
        return round(float(x),k)
    return x


def table(header, body):
    out = ['| '+' | '.join(header)+' |','|'+'|'.join('---:' if i else '---' for i in range(len(header)))+'|']
    return out+['| '+' | '.join(str(c) for c in row)+' |' for row in body]


def pct(x):
    return '—' if x is None else f'{100*x:.1f}%'


def ci(c, k=1, scale=100):
    return '—' if not c else f'{scale*c[0]:.{k}f} to {scale*c[1]:.{k}f}'


def money(x):
    return f'{x:+,.2f}' if x else '0.00'


def render(s):
    L = ['# Earned-income detection on development data','',
         'See [benchmark methods](../../docs/benchmarks.md) for the comparisons and limitations.','',
         '## Design','']
    dz = s['design']
    L += [f'- Persons: {dz["persons"]} ids drawn from 0..5999 with seed {dz["split_seed"]}; split sizes '
          + ', '.join(f'{k} {v}' for k,v in dz['split_sizes'].items())+'. Each person has the same split in both suites.',
          '- Periods (available_on): '+'; '.join(f'{k} {a} to {b}' for k,(a,b) in dz['periods'].items())+'.',
          f'- Rows: '+', '.join(f'{k} {v:,}' for k,v in dz['rows'].items())+'.',
          f'- Thresholds (validation, max earned-dollar F1): '+', '.join(f'{k} {v:.2f}' for k,v in s['thresholds'].items() if k != 'rule')+'.',
          f'- Bootstrap: {dz["boot_draws"]} consumer-cluster draws, seed {dz["boot_seed"]}. Forecast contrasts: evaluate.bootstrap (seed 481).',
          '']
    o = s['overlap']
    L += ['### Overlap between splits','',
          table(['key','train & validation','train & test','validation & test'],
                [[k,o[k]['train&validation'],o[k]['train&test'],o[k]['validation&test']] for k in ('persons','consumers','payers','templates')]),'',
          f'Canonical payers per split: {o["payers"]["train"]}/{o["payers"]["validation"]}/{o["payers"]["test"]}; '
          f'templates per split: {o["templates"]["train"]}/{o["templates"]["validation"]}/{o["templates"]["test"]}; '
          f'shared template families train & test: {o["template_families_train&test"]}; '
          f'test rows whose template appears in training: {pct(o["test_rows_with_template_seen_in_training"])}.','']
    L += ['## Test split, generator (persons and period held out)','']
    for sl in ('pooled','standard','stress'):
        r = s['test'][sl]
        L += [f'### {sl} ({r["rule"]["rows"]:,} inflows, {r["rule"]["positives"]:,} earned)','',
              *table(['candidate','precision','recall','F1','$ precision','$ recall','$ F1','AP','$ AP','Brier','ECE',
                      'conf≥0.9','acc at conf≥0.9'],
                     [[n,pct(r[n]['transaction']['precision']),pct(r[n]['transaction']['recall']),pct(r[n]['transaction']['f1']),
                       pct(r[n]['dollar']['precision']),pct(r[n]['dollar']['recall']),pct(r[n]['dollar']['f1']),
                       f'{r[n]["average_precision"]:.3f}',f'{r[n]["dollar_average_precision"]:.3f}',f'{r[n]["brier"]:.3f}',
                       f'{r[n]["ece"]:.3f}',pct(r[n]['confidence']['share_at_least_0.9']),
                       pct(r[n]['confidence']['accuracy_at_least_0.9'])] for n in NAMES]),'']
        b = s['bootstrap'][sl]
        L += table(['candidate','F1 95% CI','$ F1 95% CI','F1 − rule','$ F1 − rule'],
                   [[n,ci(b[n]['transaction_f1_ci']),ci(b[n]['dollar_f1_ci']),ci(b[n].get('transaction_f1_minus_rule_ci')),
                     ci(b[n].get('dollar_f1_minus_rule_ci'))] for n in NAMES])+['','Intervals in percentage points.','']
    L += ['### Validation (threshold selection)','',
          table(['candidate','threshold','$ F1','F1','held-out-template $ F1','selection score'],
                [[n,'—' if n == 'rule' else f'{s["thresholds"][n]:.2f}',pct(s['validation'][n]['dollar']['f1']),
                  pct(s['validation'][n]['transaction']['f1']),
                  pct(s['template_diagnostic']['validation_held_out'][n]['dollar']['f1']),
                  pct(s['selection_scores'].get(n))] for n in NAMES]),'',
          f'Selected on validation only (mean of the two validation $ F1 columns): **{s["selected_by_validation"]}**.','']
    L += ['### Predicted stream grouping (test, rows earned in gold and prediction)','',
          table(['candidate','rows','B³ precision','B³ recall','B³ F1','ARI','$ split','$ merge','streams/consumer (pred − true)'],
                [[n,g['rows'],pct(g['bcubed']['precision']),pct(g['bcubed']['recall']),pct(g['bcubed']['f1']),f'{g["ari"]:.3f}',
                  pct(g['split_merge']['split_rate']),pct(g['split_merge']['merge_rate']),f'{g["stream_count_error_mean"]:+.2f}']
                 for n,g in s['grouping'].items()]),'']
    t = s['template_diagnostic']
    L += ['## Held-out-template diagnostic','',
          f'Templates held out (seen only in training stress rows): {", ".join("`"+x+"`" for x in t["held_out_templates"])}. '
          'Learned candidates refitted without them.','',
          table(['candidate','held-out F1','held-out recall','held-out precision','held-out $ F1','seen $ F1'],
                [[n,pct(t['held_out'][n]['transaction']['f1']),pct(t['held_out'][n]['transaction']['recall']),
                  pct(t['held_out'][n]['transaction']['precision']),pct(t['held_out'][n]['dollar']['f1']),
                  pct(t['seen'][n]['dollar']['f1'])] for n in NAMES]),'',
          'Held-out test rows by gold label: '+', '.join(f'{k} {v}' for k,v in sorted(t['held_out']['rows_by_gold_label'].items()))+'.','']
    L += ['## Forecasting on matched eligible windows (test persons)','']
    for suite,f in s['forecast'].items():
        L += [f'### {suite}: {f["windows"]} windows, {f["consumers"]} consumers, mean actual ${f["mean_actual"]:,.2f}','',
              *table(['labels','rate90 MAE','calendar MAE','calendar − rate90 (95% CI)','rate90 gap vs true','calendar gap vs true'],
                     [[n,f'${f["methods"][n+"_rate90"]["mae"]:,.2f}',f'${f["methods"][n+"_calendar"]["mae"]:,.2f}',
                       f'{money(f["calendar_minus_rate90"][n]["delta"])} ({ci(f["calendar_minus_rate90"][n]["ci"],2,1)})',
                       '—' if n == 'true' else f'{money(f["label_gap"][n+"_rate90"]["gap"])} ({ci(f["label_gap"][n+"_rate90"]["ci"],2,1)})',
                       '—' if n == 'true' else f'{money(f["label_gap"][n+"_calendar"]["gap"])} ({ci(f["label_gap"][n+"_calendar"]["ci"],2,1)})']
                      for n in ('true',)+NAMES]),'',
              *table(['versus inferred rule rate90 (champion)','MAE difference (95% CI)'],
                     [[k,f'{money(v["delta"])} ({ci(v["ci"],2,1)})'] for k,v in f['versus_rule_rate90'].items()]),'',
              'Share of the rule\'s label gap closed: '+'; '.join(
                  f'{m}: '+', '.join(f'{n} {pct(v)}' for n,v in g.items()) for m,g in f['share_of_rule_gap_closed'].items())+'.','']
    L += ['## Forecasting with labels from the held-out-template models (test persons)','',
          'Same windows and forecasting rules; labels come from candidates refitted without the held-out templates, '
          'so stress-suite payroll renamed `ACH ATLS HLT #`, gig payouts renamed `ACH CREDIT …` and `PAYOUT WALLET` '
          'transfers are wording the learned models never saw.','']
    for suite,f in s['template_heldout_forecast'].items():
        L += [f'### {suite}: {f["windows"]} windows','',
              *table(['labels','rate90 MAE','calendar MAE','calendar − rate90 (95% CI)','rate90 gap vs true','calendar gap vs true',
                      'rate90 − rule rate90 (95% CI)'],
                     [[n,f'${f["methods"][n+"_rate90"]["mae"]:,.2f}',f'${f["methods"][n+"_calendar"]["mae"]:,.2f}',
                       f'{money(f["calendar_minus_rate90"][n]["delta"])} ({ci(f["calendar_minus_rate90"][n]["ci"],2,1)})',
                       '—' if n == 'true' else f'{money(f["label_gap"][n+"_rate90"]["gap"])}',
                       '—' if n == 'true' else f'{money(f["label_gap"][n+"_calendar"]["gap"])}',
                       '—' if n in ('true','rule') else
                       f'{money(f["versus_rule_rate90"][n+"_rate90"]["delta"])} ({ci(f["versus_rule_rate90"][n+"_rate90"]["ci"],2,1)})']
                      for n in ('true',)+NAMES]),'',
              'Share of the rule\'s label gap closed: '+'; '.join(
                  f'{m}: '+', '.join(f'{n} {pct(v)}' for n,v in g.items()) for m,g in f['share_of_rule_gap_closed'].items())+'.','']
    p = s['plaid']
    L += ['## Plaid development check (not used for training or selection)','']
    for pop,r in p['populations'].items():
        L += [f'### {pop}: {r["labelled_inflows"]} labelled inflows, {r["ambiguous"]} ambiguous, single annotator '
              f'({", ".join(r["annotators"])})','',
              *table(['candidate','resolvable rows','precision','recall','F1','$ F1','ambiguous predicted earned',
                      'high-confidence F1'],
                     [[n,c['resolvable']['rows'] if c['resolvable'] else 0,
                       pct(c['resolvable']['transaction']['precision']) if c['resolvable'] else '—',
                       pct(c['resolvable']['transaction']['recall']) if c['resolvable'] else '—',
                       pct(c['resolvable']['transaction']['f1']) if c['resolvable'] else '—',
                       pct(c['resolvable']['dollar']['f1']) if c['resolvable'] else '—',
                       f'{c["ambiguous_predicted_earned"]} of {r["ambiguous"]}',
                       pct(c['resolvable_high_confidence']['transaction']['f1']) if c.get('resolvable_high_confidence') else '—']
                      for n,c in r['candidates'].items()]),'']
    L += ['Gold labels the generator never trains on (unsupported): '
          +', '.join(f'{k} {v}' for k,v in sorted(p['unsupported_gold_labels'].items()))+'.','']
    L += ['## Runtime, size and importance','',
          table(['candidate','fit (s)','predict per 1,000 rows (ms)','serialized bytes'],
                [[n,f'{s["runtime"]["fit_seconds"][n]:.1f}',f'{s["runtime"]["predict_ms_per_1000"][n]:.1f}',
                  f'{s["serialized_bytes"][n]:,}'] for n in NAMES]),'',
          f'Feature extraction: {s["runtime"]["feature_seconds"]:.1f} s for {s["design"]["rows"]["featured"]:,} inflows.','']
    for n in ('behavior','hybrid_stacked'):
        L += [f'**{n} gain share (top 10):** '+', '.join(f'{k} {v:.3f}' for k,v in list(s['importance'][n].items())[:10]),'']
    ti = s['importance']['text']
    L += ['**text, strongest earned n-grams:** '+', '.join(f'`{a}` {b:+.2f}' for a,b in ti['most_earned'][:8]),'',
          '**text, strongest not-earned n-grams:** '+', '.join(f'`{a}` {b:+.2f}' for a,b in ti['least_earned'][:8]),'']
    L += ['## Failure examples','',
          'In-distribution test errors are rare (see the tables above), so examples come from the held-out-template '
          'test rows, scored by the refitted models, plus the in-distribution behavior errors.','']
    for n,fx in [(f'{n}, held-out templates',s['template_failures'][n]) for n in ('hybrid','text','behavior')]+\
            [('behavior, in-distribution test',s['failures']['behavior'])]:
        L += [f'### {n}','',*table(['kind','gold','template','rows'],[[e['kind'],e['gold'],f'`{e["template"]}`',e['rows']]
                                                                      for e in fx['errors_by_gold_label_and_template']]),'']
        for kind in ('false_positives','false_negatives'):
            L += [f'{kind.replace("_"," ")} (most confident first):','']
            L += [f'- {e["suite"]}: `{e["description"]}` ${e["amount"]:,.2f}, gold {e["gold"]}, p={e["p_earned"]}, '
                  f'prior same {e["prior_same"]}, median gap {e["median_gap"]}, mirror {e["mirror_outflow"]}'
                  for e in fx[kind][:5]]+['']
    L += ['### Plaid (hybrid)','']+[f'- {e["population"]}: `{e["description"]}` ${e["amount"]:,.2f}, gold {e["gold"]}, '
                                   f'p={e["p_earned"]}' for e in p['failure_examples']]+['']
    inv = s['invariance']
    L += ['## Checks','',f'- Future invariance: {inv["rows_checked"]:,} rows of {inv["persons"]} test persons as of {inv["cutoff"]}; '
          f'persons with any changed feature or probability: {inv["persons_with_changes"]}.',
          f'- Observation visibility: inflows posted on or before the observation start '
          f'({s["visibility"]["excluded"].get("pre_observation_inflows",0):,}) or on a gap day '
          f'({s["visibility"]["excluded"].get("gap_day_inflows",0):,}) are excluded; behavioral features reset after each gap '
          f'({s["visibility"]["excluded"].get("consumers_with_gap_after_start",0):,} consumer histories split). Ineligible featured rows '
          f'after an independent recheck: {s["visibility"]["featured_rows_ineligible"]} (train/validation/test targets '
          f'{s["visibility"]["train_targets_ineligible"]}/{s["visibility"]["validation_targets_ineligible"]}/'
          f'{s["visibility"]["test_targets_ineligible"]}); forecast-window inflows without a prediction lookup: '
          f'{s["visibility"]["forecast_inflows_without_lookup"]}.',
          f'- Rule rate90 reproduces Baseline `forecast.predict` on every window: {s["forecast_rule_mismatches"] == 0}.',
          f'- Protected manifests verified before and after: {s["protection"]}.','']
    flat = [y for x in L for y in (x if isinstance(x,list) else [x])]
    return '\n'.join(flat)+'\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--persons',type=int,default=PERSONS)
    ap.add_argument('--out',default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    bad = verify_protected()
    if bad:
        raise SystemExit('protected files differ: '+'; '.join(bad))
    t0 = time.perf_counter()
    splits = split_people(args.persons)
    d, feat_s = build_generator(splits)
    train, val, test = d.period('train'), d.period('validation'), d.period('test')
    models, fit_s = fit_all(d,train)
    P, pred_s, n_pred = predict_all(models,d,np.isin(d['split'],['validation','test']))
    th = thresholds_for(P,d,val)
    hats = {n:np.nan_to_num(P[n],nan=-1) >= th[n] for n in NAMES}
    clusters = cluster_arrays(d,hats)
    s = {'design':{'persons':args.persons,'split_seed':SPLIT_SEED,'split_sizes':{k:len(v) for k,v in splits.items()},
                   'periods':PERIODS,'forecast_cuts':FORECAST_CUTS,'boot_seed':BOOT_SEED,'boot_draws':BOOT_DRAWS,
                   'lightgbm':im.LGB_PARAMS,'text_C':im.TEXT_C,'oof_folds':im.OOF_FOLDS,'features':list(im.FEATURES),
                   'rows':{'featured':int(d.n),'train':int(train.sum()),'validation':int(val.sum()),'test':int(test.sum())}},
         'thresholds':th}
    s['validation'] = {n:scores(d['y'][val],P[n][val],hats[n][val],d['cents'][val]) for n in NAMES}
    s['test'], s['bootstrap'] = {}, {}
    for sl in ('pooled',)+SUITES:
        m = test if sl == 'pooled' else test & (d['suite'] == sl)
        s['test'][sl] = {n:scores(d['y'][m],P[n][m],hats[n][m],d['cents'][m]) for n in NAMES}
        s['bootstrap'][sl] = bootstrap_f1(d['person'][m],d['y'][m],{n:hats[n][m] for n in NAMES},d['cents'][m])
    s['grouping'] = {n:grouping(d,test,hats[n],clusters[n]) for n in NAMES}
    s['overlap'] = overlap(d,splits)
    H = held_out_templates(d,train,val,test)
    s['template_diagnostic'], P_h, th_h, inH = template_diagnostic(d,train,val,test,H)
    hats_h = {n:np.nan_to_num(P_h[n],nan=-1) >= th_h[n] for n in NAMES}
    windows_h, _, missing_h = forecast_windows(d,splits['test'],hats_h,cluster_arrays(d,hats_h))
    s['template_heldout_forecast'] = forecast_summary(windows_h)
    s['template_failures'] = {n:failures(d,test & inH,P_h,th_h,n) for n in ('hybrid','text','behavior')}
    vh = s['template_diagnostic']['validation_held_out']
    s['selection_scores'] = {n:(s['validation'][n]['dollar']['f1']+vh[n]['dollar']['f1'])/2 for n in LEARNED}
    s['selected_by_validation'] = max(LEARNED,key=lambda n:s['selection_scores'][n])
    windows, mismatches, missing = forecast_windows(d,splits['test'],hats,clusters)
    s['forecast'], s['forecast_rule_mismatches'] = forecast_summary(windows), mismatches
    s['visibility'] = {**audit_visibility(d),'forecast_inflows_without_lookup':int(missing+missing_h),
                       'excluded':d.excluded}
    s['plaid'] = plaid_check(models,th)
    s['invariance'] = invariance_check(models,splits['test'][:INVARIANCE_PERSONS])
    s['importance'] = {n:models[n].importance() for n in LEARNED}
    s['serialized_bytes'] = {n:models[n].size() for n in NAMES}
    s['failures'] = {n:failures(d,test,P,th,n) for n in ('hybrid','text','behavior')}
    s['runtime'] = {'feature_seconds':feat_s,'fit_seconds':fit_s,
                    'predict_ms_per_1000':{n:1000*1000*pred_s[n]/n_pred for n in NAMES},
                    'total_seconds':time.perf_counter()-t0,'note':'wall-clock; varies between runs'}
    after = verify_protected()
    s['protection'] = not after
    out.mkdir(parents=True, exist_ok=True)
    s = rnd(s)
    (out/'summary.json').write_text(json.dumps(s,indent=1,default=str)+'\n',encoding='utf8',newline='\n')
    (out/'report.md').write_text(render(s),encoding='utf8',newline='\n')
    with (out/'metrics.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['slice','candidate','rows','precision','recall','f1','dollar_precision','dollar_recall','dollar_f1',
                    'average_precision','brier','ece'])
        for sl,r in [('validation',s['validation'])]+[(f'test_{k}',v) for k,v in s['test'].items()]+\
                [(f'template_{k}',s['template_diagnostic'][k]) for k in ('held_out','seen')]:
            for n in NAMES:
                x = r[n]
                w.writerow([sl,n,x['rows'],x['transaction']['precision'],x['transaction']['recall'],x['transaction']['f1'],
                            x['dollar']['precision'],x['dollar']['recall'],x['dollar']['f1'],x['average_precision'],
                            x['brier'],x['ece']])
    with (out/'windows.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=list(windows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(windows)
    if after:
        raise SystemExit('protected files changed during the run: '+'; '.join(after))
    if s['visibility']['featured_rows_ineligible'] or s['visibility']['forecast_inflows_without_lookup']:
        raise SystemExit(f'visibility check failed: {s["visibility"]}')
    print(f'detection: {d.n:,} featured inflows; selected {s["selected_by_validation"]}; '
          f'{s["runtime"]["total_seconds"]:.0f} s; outputs in {out}/')
    return s


if __name__ == '__main__':
    main()
