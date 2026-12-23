"""Development corpus builder (Data audit).

Imports the pinned Plaid sandbox-custom-users configs into the normalized
schema, applies a hand-authored label table, and writes:

  dev_corpus/transactions.jsonl          one schema.Txn per line
  dev_corpus/labels_retrospective.jsonl  one annotation.Retrospective per line (kept apart)
  dev_corpus/sources.json                provenance, one schema.Source per config file

Everything here is DEVELOPMENT data. Reserved evaluation sources are listed in
dev_corpus/reserved.json by identifier and URL pattern only; this module never
reads them.

Plaid's raw amounts are positive for money out, so amount_cents = -amount*100.
Configs set roll_dates_forward, so dates are relative to the retrieval date and
are not real calendar observations.
"""
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from income_stream_forecaster.classification import annotation
from income_stream_forecaster.classification import schema
from income_stream_forecaster.classification import taxonomy

RAW_URL = 'https://raw.githubusercontent.com/plaid/sandbox-custom-users/{commit}/{path}'
INCOME_GROUPS = ('earned','non_earned_income')


def _cents(amount):
    value = Decimal(str(amount))*100
    if value != value.to_integral_value():
        raise ValueError(f'amount {amount} has fractional cents')
    return -int(value)


def plaid_transactions(config, source_id, consumer_id, dropped=None):
    """Zero-amount rows carry no money and are dropped; they are appended to dropped if given."""
    rows = []
    for i,acct in enumerate(config.get('override_accounts',[])):
        if not acct.get('type'):
            continue                                  # template entries have no account type
        subtype = acct.get('subtype') or 'unknown'
        account_id = f'a{i}-{subtype.replace(" ","-")}'
        for j,t in enumerate(acct.get('transactions') or []):
            if _cents(t['amount']) == 0:
                if dropped is not None:
                    dropped.append({'source_id':source_id,'transaction_id':f'{account_id}-t{j:03d}','reason':'zero amount'})
                continue
            rows.append(schema.Txn(source_id,consumer_id,account_id,f'{account_id}-t{j:03d}',0,
                                   t['date_posted'],t['date_posted'],t.get('date_transacted'),
                                   _cents(t['amount']),t.get('currency') or 'USD',t['description'],'posted',
                                   acct['type'],subtype))
    return rows


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Business-account fixtures: kept out of the primary consumer population.
BUSINESS_FILES = {'transactions/business_account.json','income/SMBCustomUser.json'}


def plaid_source(root, path, commit, retrieved_on):
    rel = Path(path).relative_to(root).as_posix()
    return schema.Source(f'plaid:{rel[:-5]}',f'Plaid sandbox-custom-users {rel}',RAW_URL.format(commit=commit,path=rel),
                         'MIT','synthetic','development',retrieved_on,_sha(path),
                         'plaid amount sign flipped; cents; available_on=posted_on=date_posted; one consumer per file',
                         'roll_dates_forward: dates are relative to retrieval, not real',
                         'business' if rel in BUSINESS_FILES else 'consumer')


def source_path(corpus_dir, source):
    kind,rel = source.source_id.split(':',1)
    return Path(corpus_dir)/'sources'/kind/f'{rel}.json'


def _matches(entry, t):
    return entry['description'] == t.description and t.source_id in entry.get('sources',[t.source_id])


def apply_label_table(rows, table, annotator):
    """Label every depository inflow from the table. Returns (labels, unmatched inflows)."""
    labels, unmatched = [], []
    for t in rows:
        if t.amount_cents <= 0 or t.account_type != 'depository':
            continue
        hits = [e for e in table if _matches(e,t)]
        if len(hits) > 1:
            raise ValueError(f'{t.source_id} {t.transaction_id}: "{t.description}" matches {len(hits)} table entries')
        if not hits:
            unmatched.append(t)
            continue
        e = hits[0]
        income = taxonomy.LABELS[e['label']].group in INCOME_GROUPS
        payer = f'{t.consumer_id}:{e["payer"]}' if e.get('payer') else None
        stream = f'{payer}:{e.get("stream","main")}' if income and payer else None
        labels.append(annotation.Retrospective(t.source_id,t.account_id,t.transaction_id,e['label'],e.get('channel'),
                                               e.get('ambiguity_reason'),payer,stream,annotator,e['evidence'],
                                               e['confidence'],e.get('notes','')))
    return labels, unmatched


def write_jsonl(path, rows):
    with open(path,'w',encoding='utf8',newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r._asdict(),ensure_ascii=True)+'\n')


def read_jsonl(path, cls):
    out = []
    for line in Path(path).read_text(encoding='utf8').splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(cls(**{k:tuple(v) if isinstance(v,list) else v for k,v in d.items()}))
    return out


def reserved_violations(sources, reserved):
    return [f'{s.source_id}: url matches reserved dataset {r["id"]}'
            for s in sources for r in reserved if any(p.lower() in s.url.lower() for p in r['url_patterns'])]


def build(plaid_dir, table_path, out_dir, commit, retrieved_on, annotator='annotator-1'):
    plaid_dir, out_dir = Path(plaid_dir), Path(out_dir)
    sources, rows, dropped = [], [], []
    for p in sorted(plaid_dir.rglob('*.json'),key=lambda p:p.relative_to(plaid_dir).as_posix()):
        src = plaid_source(plaid_dir,p,commit,retrieved_on)
        txns = plaid_transactions(json.loads(p.read_text(encoding='utf8')),src.source_id,src.source_id,dropped)
        if txns:
            sources.append(src)
            rows += txns
    table = json.loads(Path(table_path).read_text(encoding='utf8'))
    labels, unmatched = apply_label_table(rows,table,annotator)
    if unmatched:
        raise ValueError('unlabelled inflows: '+'; '.join(f'{t.source_id} "{t.description}"' for t in unmatched[:5]))
    out_dir.mkdir(parents=True,exist_ok=True)
    write_jsonl(out_dir/'transactions.jsonl',rows)
    write_jsonl(out_dir/'labels_retrospective.jsonl',labels)
    (out_dir/'sources.json').write_text(json.dumps([s._asdict() for s in sources],indent=1)+'\n',encoding='utf8',newline='\n')
    report = {'sources':len(sources),'transactions':len(rows),'labels':len(labels),'dropped':dropped}
    (out_dir/'import_report.json').write_text(json.dumps(report,indent=1)+'\n',encoding='utf8',newline='\n')
    return sources, rows, labels


def load_corpus(corpus_dir):
    d = Path(corpus_dir)
    return {'sources':schema.load_sources(d/'sources.json'),
            'transactions':read_jsonl(d/'transactions.jsonl',schema.Txn),
            'labels':read_jsonl(d/'labels_retrospective.jsonl',annotation.Retrospective),
            'manifest':json.loads((d/'manifest.json').read_text(encoding='utf8')),
            'reserved':json.loads((d/'reserved.json').read_text(encoding='utf8'))}


def population(corpus, name):
    """Rows and labels whose source belongs to one population ('consumer' is the primary one)."""
    keep = {k for k,s in corpus['sources'].items() if s.population == name}
    return ([t for t in corpus['transactions'] if t.source_id in keep],
            [a for a in corpus['labels'] if a.source_id in keep])


def verify_source_files(corpus_dir, sources):
    errors = []
    for s in sources.values():
        p = source_path(corpus_dir,s)
        if not p.exists():
            errors.append(f'{s.source_id}: file {p.name} is missing')
        elif _sha(p) != s.sha256:
            errors.append(f'{s.source_id}: sha256 does not match')
    return errors


# ---- frozen generator (data.py), development consumers only ----

GENERATOR_NOT_INCOME = {'TRANSFER FROM SAVINGS':('transfer_own_account','internal'),
                        'VENMO CASHOUT':('transfer_own_account','wallet'),
                        'PAYOUT WALLET':('transfer_own_account','wallet'),
                        'REFUND PAYROLL ATLAS':('refund_return','ach'),
                        'LOAN':('loan_credit_proceeds','ach'),
                        'DIRECT DEP REVERSAL':('reversal_correction','ach')}


def generator_sources(retrieved_on):
    from income_stream_forecaster import data
    sha = _sha(data.ROOT/'data.py')
    return [schema.Source(f'generator:{suite}',f'Frozen Baseline generator ({suite} suite)','file:data.py','project-internal',
                          'synthetic','development',retrieved_on,sha,
                          'Event -> Txn; day numbers -> dates from data.EPOCH; labels from generator truth',
                          'development consumers 0-5999 only; calibration and test consumers stay Baseline holdouts')
            for suite in ('standard','stress')]


def generator_rows(person, suite):
    """Txn rows and generator-truth labels for one Baseline development consumer."""
    from income_stream_forecaster import data
    if not 0 <= person < data.CONFIG['development_end']:
        raise ValueError(f'person {person} is not a Baseline development consumer')
    _, _, _, events, truth = data.generate(person,suite)
    source, consumer = f'generator:{suite}', f'gen-{suite}-{person}'
    iso = lambda d:data.date.fromordinal(data.EPOCH+d).isoformat()
    rows, labels = [], []
    for e in events:
        account = f'{consumer}:{e.account}'          # generator account names repeat across consumers
        rows.append(schema.Txn(source,consumer,account,e.uid,0,iso(e.available),iso(e.day),iso(e.day),e.amount,
                               e.currency,e.description,e.status,'depository',e.account))
        if e.amount <= 0:
            continue
        payer = truth.get((e.account,e.uid))
        if payer:
            label = 'payroll' if payer.startswith('Atlas') else 'gig_payout'
            pid = f'{consumer}:{payer}'
            labels.append(annotation.Retrospective(source,account,e.uid,label,'ach',None,pid,f'{pid}:main',
                                                   'generator','generator_truth','high'))
        else:
            label, channel = GENERATOR_NOT_INCOME[e.description]
            labels.append(annotation.Retrospective(source,account,e.uid,label,channel,None,None,None,
                                                   'generator','generator_truth','high'))
    return rows, labels


def development_side(corpus_dir, generator_consumers=None):
    """Complete leakage keys of all development data, as frozen_eval.evaluate requires.

    Covers every Plaid row (both populations) and the frozen generator's development
    consumers in both suites; generator_consumers limits that count (default: all 6000).
    """
    from income_stream_forecaster import data
    from income_stream_forecaster import leakage
    c = load_corpus(corpus_dir)
    rows, labels = list(c['transactions']), list(c['labels'])
    n = data.CONFIG['development_end'] if generator_consumers is None else generator_consumers
    for suite in ('standard','stress'):
        for person in range(n):
            r, l = generator_rows(person,suite)
            rows += r
            labels += l
    return leakage.keys(rows,labels)
