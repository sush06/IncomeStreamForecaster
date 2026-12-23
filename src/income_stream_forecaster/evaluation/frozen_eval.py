"""Scoring interface for an independently frozen evaluation corpus (Development).

Development code never reads a frozen corpus. This module does, and returns
aggregate metrics only. A corpus directory holds:

  transactions.jsonl          schema.Txn rows, every revision
  labels_retrospective.jsonl  annotation.Retrospective gold labels (never passed to the candidate)
  sources.json                schema.Source rows; population 'consumer' is primary, 'business' is scored apart
  manifest.json               corpus_id, file hashes, access limit, salted leakage keys (with family ids)
  access_log.jsonl            append-only: a 'start' line per access and an 'outcome' line (created here)

The protocol (JSON) is registered before the run and states: corpus_id,
entry_point ('file.py:function'), candidate_files (names), candidate_sha256,
cutoffs (ISO dates) and target_window_days. The caller passes the protocol's
sha256, the candidate files and the development side (leakage.keys of all
development data).

Refusals happen before an access is used, in this order: protocol hash and
fields, corpus id, candidate file names and hash, corpus file hashes, source
coverage, gold coverage (every eligible target has exactly one gold label;
counts only), evaluation leakage keys complete, development metadata complete,
leakage gate (consumer, payer, template, template family, near duplicate,
temporal), isolation scan (no evaluation description in any candidate file),
access limit, candidate load (entry point defined in a registered file, no
unregistered local module). The access is then logged and the candidate runs.

At each cutoff the candidate sees annotation.as_of_view: the latest posted
revision available on or before the cutoff, nothing later. Targets are
positive posted inflows whose visible revision became available within
target_window_days before the cutoff, scored against the retrospective gold
label with the visible amount. Pending rows and rows first visible after the
last cutoff are never targets and need no gold.

A target can be eligible at several cutoffs. 'primary' scores each
(source, account, transaction) once, with the visible row and the prediction
from its first eligible cutoff, so later revisions and later predictions never
rewrite it. 'repeated_observations' pools every (cutoff, target) pair, and
'cutoffs' keeps one report per cutoff. Gold stream ids and predicted clusters
are both namespaced by consumer and cutoff before grouping is scored, so a
local cluster id such as 'A' never merges two consumers.

Candidate output, warnings and logging are suppressed while it runs. Its
exceptions are replaced by CandidateFailed naming only the exception type,
raised outside the handler so no traceback chain carries the original message.
Invalid predictions are reported as counts by kind.

Limitation: the candidate runs in this process. This prevents accidents, not
deliberate cheating: code can still open the corpus files, and modules this
evaluator already imported (taxonomy, schema, ...) are shared with it.
"""
import builtins
import contextlib
import hashlib
import importlib
import io
import json
import logging
import math
import os
import sys
import sysconfig
import types
import warnings
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from income_stream_forecaster.classification import annotation
from income_stream_forecaster.classification import devcorpus
from income_stream_forecaster import leakage
from income_stream_forecaster.evaluation import metrics2a
from income_stream_forecaster.classification import schema
from income_stream_forecaster.classification import taxonomy

FILES = ('transactions.jsonl','labels_retrospective.jsonl','sources.json')
PRED_FIELDS = {'label','cluster','confidence','p_earned'}
MIN_SCAN_LENGTH = 8          # shorter evaluation strings ('CARD') would match ordinary code


class Refused(Exception):
    """Raised before an access is used."""


class CandidateFailed(Exception):
    """Raised after the access is logged. Its message never quotes corpus content."""


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(paths):
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode('utf8')+b'\0'+p.read_bytes()+b'\0')
    return h.hexdigest()


def write_manifest(corpus_dir, corpus_id, max_accesses, salt, side):
    d = Path(corpus_dir)
    hs = leakage.hashed(side,salt)
    manifest = {'corpus_id':corpus_id,'max_accesses':max_accesses,
                'files':{f:_sha(d/f) for f in FILES},
                'leakage_side':{'consumers':sorted(hs['consumers']),'payers':sorted(hs['payers']),
                                'templates':sorted(hs['templates']),
                                'bands':{t:sorted(b) for t,b in sorted(hs['bands'].items())},
                                'grams':{t:sorted(g) for t,g in sorted(hs['grams'].items())},
                                'families':dict(sorted(hs['families'].items())),
                                'first_date':hs['first_date'],'last_date':hs['last_date'],'salt':salt}}
    (d/'manifest.json').write_text(json.dumps(manifest,indent=1)+'\n',encoding='utf8',newline='\n')
    return manifest


def _side(m):
    s = m.get('leakage_side') or {}
    out = dict(s)
    for k in ('consumers','payers','templates'):
        if k in s:
            out[k] = set(s[k])
    for k in ('bands','grams'):
        if k in s:
            out[k] = {t:set(v) for t,v in s[k].items()}
    return out


# ---- candidate loading and execution ----

def _norm(p):
    return os.path.normcase(os.path.abspath(str(p)))


def _library_dirs():
    paths = sysconfig.get_paths()
    dirs = {paths[k] for k in ('stdlib','platstdlib','purelib','platlib') if k in paths}
    return tuple(_norm(d)+os.sep for d in dirs)


def _local_unregistered(names, registered):
    lib, bad = _library_dirs(), []
    for n in sorted(names):
        f = getattr(sys.modules.get(n),'__file__',None)
        if f and not _norm(f).startswith(lib) and _norm(f) not in registered:
            bad.append(n)
    return bad


@contextlib.contextmanager
def _quiet():
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                warnings.catch_warnings():
            warnings.simplefilter('ignore')
            yield
    finally:
        logging.disable(previous)


def _type_name(exc_type):
    """Only builtin exception names are echoed; a candidate could name its own class after a description."""
    name = getattr(exc_type,'__name__','')
    return name if getattr(builtins,name,None) is exc_type else 'non-builtin exception'


def _run_quietly(fn, *args):
    """(result, error type name or None). Never lets the candidate's exception object escape."""
    error = None
    try:
        with _quiet():
            result = fn(*args)
    except KeyboardInterrupt:
        raise
    except BaseException as e:            # SystemExit included: its message may quote a row
        error, result = _type_name(type(e)), None
    return result, error


def _load(files, entry, state):
    registered = {_norm(f):Path(f) for f in files}
    file_name, _, func = entry.partition(':')
    entry_path = next((p for p in registered.values() if p.name == file_name),None)
    if entry_path is None or not func:
        raise Refused('entry point is not in a registered candidate file')
    for d in sorted({_norm(p.parent) for p in registered.values()}):
        sys.path.insert(0,d)
        state['paths'].append(d)
    name = f'_frozen_candidate_{hashlib.sha256(entry.encode()).hexdigest()[:12]}'
    module = types.ModuleType(name)
    module.__file__ = str(entry_path)
    source = entry_path.read_bytes()
    sys.modules[name] = module
    importlib.invalidate_caches()
    _, error = _run_quietly(exec,compile(source,str(entry_path),'exec'),module.__dict__)
    if error:
        raise Refused(f'candidate failed to load ({error})')
    bad = _local_unregistered(set(sys.modules)-state['before']-{name},registered)
    if bad:
        raise Refused(f'candidate imports {len(bad)} unregistered local module(s)')
    fn = module.__dict__.get(func)
    code = getattr(fn,'__code__',None)
    if not callable(fn) or code is None or _norm(code.co_filename) not in registered:
        raise Refused('entry point is not a function defined in the registered candidate files')
    return fn, registered


# ---- prediction validation ----

def _problems(preds, visible, all_keys):
    if not isinstance(preds,dict):
        return Counter(not_a_mapping=1)
    bad = Counter()
    for k,v in preds.items():
        if not (isinstance(k,tuple) and len(k) == 3 and all(isinstance(x,str) for x in k)) or k not in all_keys:
            bad['unknown_key'] += 1
        elif k not in visible:
            bad['not_visible_at_cutoff'] += 1
        elif visible[k].amount_cents <= 0:
            bad['outflow_key'] += 1
        elif not isinstance(v,dict):
            bad['bad_value'] += 1
        else:
            if set(v)-PRED_FIELDS:
                bad['unknown_field'] += 1
            if not isinstance(v.get('label'),str) or v['label'] not in taxonomy.LABELS:
                bad['unknown_label'] += 1
            c = v.get('cluster')
            if c is not None and not (isinstance(c,str) and c):
                bad['bad_cluster'] += 1
            for f in ('confidence','p_earned'):
                x = v.get(f)
                if x is None:
                    continue
                if isinstance(x,bool) or not isinstance(x,(int,float)):
                    bad['probability_not_a_number'] += 1
                elif not math.isfinite(x):
                    bad[f'{f}_not_finite'] += 1
                elif not 0 <= x <= 1:
                    bad[f'{f}_out_of_range'] += 1
    return bad


# ---- scoring ----

def _score(items):
    """items: (target id, gold Retrospective, visible Txn, prediction dict or None, cutoff)."""
    earned = {n for n in taxonomy.LABELS if taxonomy.earned(n)}
    g = {i:gold.label for i,gold,_,_,_ in items}
    p = {i:(pred['label'] if pred else 'ambiguous') for i,_,_,pred,_ in items}
    cents = {i:row.amount_cents for i,_,row,_,_ in items}
    out = {'labelled_inflows':len(items),'missing_predictions':sum(pred is None for *_,pred,_ in items),
           'classification':{k:v for k,v in metrics2a.classification(g,p).items() if k != 'confusion'},
           'earned':metrics2a.binary(g,p,earned),
           'earned_dollar':metrics2a.dollar_weighted(g,p,cents,earned),
           'abstention':metrics2a.abstention(g,p),
           'confusion_dollars':{f'{a}->{b}':v for (a,b),v in sorted(metrics2a.confusion_dollars(g,p,cents).items())}}
    income = lambda name:taxonomy.LABELS[name].group in ('earned','non_earned_income')
    both = [(i,gold,row,pred,c) for i,gold,row,pred,c in items if gold.stream_id and pred and income(pred['label'])]
    space = lambda row,c:json.dumps([row.consumer_id,c])      # consumer and cutoff, unambiguous
    gs = {i:f'{space(row,c)}|{gold.stream_id}' for i,gold,row,_,c in both}
    ps = {i:f'{space(row,c)}|{pred["cluster"]}' if pred.get('cluster') else f'single:{n}'
          for n,(i,_,row,pred,c) in enumerate(both)}
    out['grouping'] = {'rows':len(both),'pairwise':metrics2a.pairwise(gs,ps),'bcubed':metrics2a.bcubed(gs,ps),
                       'ari':metrics2a.ari(gs,ps),'split_merge':metrics2a.split_merge(gs,ps,cents)}

    def calib(field, outcome):
        vals = [(pred.get(field),outcome(gold,pred)) for _,gold,_,pred,_ in items if pred]
        if not items or len(vals) < len(items) or any(v is None for v,_ in vals):
            return None
        return metrics2a.calibration([v for v,_ in vals],[o for _,o in vals])
    # Predicted-class confidence is judged by whether the label is right; the earned
    # probability by whether the gold label is earned. They answer different questions.
    out['label_confidence_calibration'] = calib('confidence',lambda gold,pred:int(gold.label == pred['label']))
    out['earned_probability_calibration'] = calib('p_earned',lambda gold,pred:int(gold.label in earned))
    out['probability_coverage'] = {f:sum(bool(pred) and pred.get(f) is not None for *_,pred,_ in items)
                                   for f in ('confidence','p_earned')}
    return out


def _accesses(log):
    if not log.exists():
        return 0
    return sum(json.loads(l).get('event') == 'start' for l in log.read_text(encoding='utf8').splitlines() if l.strip())


def _append(log, entry):
    with open(log,'a',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(entry)+'\n')


def _protocol_fields(proto):
    cutoffs = proto.get('cutoffs')
    try:
        ok = (isinstance(cutoffs,list) and cutoffs and all(date.fromisoformat(c).isoformat() == c for c in cutoffs)
              and cutoffs == sorted(set(cutoffs)))
    except (TypeError,ValueError):
        ok = False
    window = proto.get('target_window_days')
    if not ok or not isinstance(window,int) or isinstance(window,bool) or window < 1:
        raise Refused('protocol must give sorted ISO cutoffs and a positive target_window_days')
    if not isinstance(proto.get('entry_point'),str) or not isinstance(proto.get('candidate_files'),list):
        raise Refused('protocol must give entry_point and candidate_files')
    return cutoffs, window


def eligible_targets(rows, cutoffs, window):
    """{cutoff: {key: visible row}} of positive posted inflows that became visible in (cutoff-window, cutoff]."""
    out = {}
    for cutoff in cutoffs:
        lo = (date.fromisoformat(cutoff)-timedelta(days=window)).isoformat()
        out[cutoff] = {(t.source_id,t.account_id,t.transaction_id):t for t in annotation.as_of_view(rows,cutoff)
                       if t.amount_cents > 0 and lo < t.available_on <= cutoff}
    return out


def gold_coverage(targets, gold_keys):
    """Counts of eligible targets with no gold label and with more than one."""
    eligible = set().union(*targets.values()) if targets else set()
    n = Counter(k for k in gold_keys if k in eligible)
    return {'eligible':len(eligible),'missing':sum(k not in n for k in eligible),
            'duplicate':sum(v > 1 for v in n.values())}


def evaluate(corpus_dir, protocol_path, protocol_sha256, candidate_files, dev_side):
    d = Path(corpus_dir)
    if _sha(protocol_path) != protocol_sha256:
        raise Refused('protocol document does not match the stated sha256')
    proto = json.loads(Path(protocol_path).read_text(encoding='utf8'))
    cutoffs, window = _protocol_fields(proto)
    manifest = json.loads((d/'manifest.json').read_text(encoding='utf8'))
    if proto.get('corpus_id') != manifest['corpus_id']:
        raise Refused('protocol names a different corpus')
    files = [Path(f) for f in candidate_files]
    if sorted(f.name for f in files) != sorted(proto['candidate_files']) or code_hash(files) != proto.get('candidate_sha256'):
        raise Refused('candidate files do not match the protocol')
    for f in FILES:
        if f not in manifest['files'] or _sha(d/f) != manifest['files'][f]:
            raise Refused(f'corpus file {f} does not match its manifest hash')
    rows = devcorpus.read_jsonl(d/'transactions.jsonl',schema.Txn)
    sources = schema.load_sources(d/'sources.json')
    if {t.source_id for t in rows}-set(sources) or schema.validate_sources(list(sources.values())):
        raise Refused('sources.json must describe every source with a valid population')
    labels = devcorpus.read_jsonl(d/'labels_retrospective.jsonl',annotation.Retrospective)
    targets = eligible_targets(rows,cutoffs,window)
    cover = gold_coverage(targets,[(a.source_id,a.account_id,a.transaction_id) for a in labels])
    if cover['missing'] or cover['duplicate']:
        raise Refused(f'gold coverage of eligible targets failed: {cover["missing"]} eligible target(s) without gold, '
                      f'{cover["duplicate"]} eligible target(s) with duplicate gold, of {cover["eligible"]}')
    ev_side = _side(manifest)
    if leakage.validate_side(ev_side) or ev_side.get('salt') is None:
        raise Refused('evaluation leakage keys in the manifest are incomplete')
    if dev_side is None or leakage.validate_side(dev_side):
        raise Refused('development metadata is missing or incomplete: '
                      +('none given' if dev_side is None else '; '.join(leakage.validate_side(dev_side))))
    leak = leakage.check(dev_side,ev_side)
    if not leak['ok']:
        raise Refused('leakage gate failed: '+json.dumps({k:v for k,v in leak.items() if k != 'ok'}))
    strings = {s for t in rows for s in (t.description,leakage.template(t.description)) if len(s) >= MIN_SCAN_LENGTH}
    isolation = leakage.artifact_scan(files,strings)
    if isolation['strings_found'] or not isolation['files_scanned']:
        raise Refused('isolation scan failed: '+json.dumps(isolation))
    log = d/'access_log.jsonl'
    used = _accesses(log)
    if used >= manifest['max_accesses']:
        raise Refused(f'access limit reached ({used} of {manifest["max_accesses"]})')

    state = {'before':set(sys.modules),'paths':[]}
    try:
        fn, registered = _load(files,proto['entry_point'],state)
        if code_hash(files) != proto['candidate_sha256']:
            raise Refused('candidate files changed while loading')
        access = used+1
        _append(log,{'event':'start','access':access,'time':datetime.now(timezone.utc).isoformat(timespec='seconds'),
                     'corpus_id':manifest['corpus_id'],'protocol_id':proto.get('protocol_id'),
                     'protocol_sha256':protocol_sha256,'candidate_sha256':proto['candidate_sha256']})
        outcome = _predict_all(fn,registered,state,rows,cutoffs)
        if isinstance(outcome,str):
            _append(log,{'event':'outcome','access':access,'status':'failed',
                         'error_type':outcome.split(':',1)[0]})
            raise CandidateFailed(outcome.split(':',1)[1])
        _append(log,{'event':'outcome','access':access,'status':'ok'})
    finally:
        for n in set(sys.modules)-state['before']:
            sys.modules.pop(n,None)
        for p in state['paths']:
            if p in sys.path:
                sys.path.remove(p)

    gold = {(a.source_id,a.account_id,a.transaction_id):a for a in labels}
    pops = ('consumer','business')
    repeated, first, per_cut = {p:[] for p in pops}, {p:{} for p in pops}, {}
    for cutoff in cutoffs:                                   # sorted, so the first sighting wins
        preds = outcome[cutoff][1]
        cut_items = {p:[] for p in pops}
        for k,row in sorted(targets[cutoff].items()):
            pop = sources[row.source_id].population
            item = ((cutoff,)+k,gold[k],row,preds.get(k),cutoff)
            cut_items[pop].append(item)
            first[pop].setdefault(k,item)
        per_cut[cutoff] = _score(cut_items['consumer'])
        for p in pops:
            repeated[p] += cut_items[p]
    counts = lambda p:{'unique':len(first[p]),'observations':len(repeated[p]),
                       'repeated':len(repeated[p])-len(first[p])}
    return {'access':access,'corpus_id':manifest['corpus_id'],'protocol_id':proto.get('protocol_id'),
            'leakage':leak,'isolation':isolation,
            'population_rows':dict(sorted(Counter(sources[t.source_id].population for t in rows).items())),
            'targets':counts('consumer'),'business_targets':counts('business'),
            'primary':_score(list(first['consumer'].values())),
            'repeated_observations':_score(repeated['consumer']),
            'business':_score(list(first['business'].values())) if first['business'] else None,
            'business_repeated_observations':_score(repeated['business']) if repeated['business'] else None,
            'cutoffs':per_cut}


def _predict_all(fn, registered, state, rows, cutoffs):
    """{cutoff: (visible rows by key, validated predictions)} or 'error_type:message' on failure."""
    all_keys = {(t.source_id,t.account_id,t.transaction_id) for t in rows}
    out = {}
    for cutoff in cutoffs:
        visible = {(t.source_id,t.account_id,t.transaction_id):t for t in annotation.as_of_view(rows,cutoff)}
        preds, error = _run_quietly(fn,list(visible.values()),cutoff)
        if error:
            return f'{error}:candidate raised {error} at cutoff {cutoff}'
        if _local_unregistered(set(sys.modules)-state['before'],registered):
            return f'unregistered_import:candidate imported an unregistered local module at cutoff {cutoff}'
        bad = _problems(preds,visible,all_keys)
        if bad:
            return ('invalid_predictions:invalid predictions at cutoff '
                    f'{cutoff}: '+', '.join(f'{k}={v}' for k,v in sorted(bad.items())))
        out[cutoff] = (visible,{k:{f:v.get(f) for f in PRED_FIELDS} for k,v in preds.items()})
    return out
