"""Reproducible audit of the development data (income-audit).

Checks, each reported with its errors:
  protection      benchmark, original snapshot, forecasting and generator hashes
  source_files    every development source file matches its recorded sha256
  sources_valid, transactions_valid, roles, reserved_urls
  labels_valid, label_coverage   one valid label per depository inflow
  rebuild         rebuilding the corpus from the pinned files is byte-identical
  fixtures        the Baseline fixtures/ folder equals the pinned copies
  generator       development consumers from data.py validate and are fully labelled
  isolation       no reserved dataset is present in the project, by path or content hash

It also reports counts and the overlap between development parts (which is
expected, and is why development numbers are not evaluation numbers). The
output holds counts only, never descriptions. Writes dev_corpus/audit.json and
dev_corpus/audit.md. No timestamps, so reruns are byte-identical.
"""
import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from income_stream_forecaster.classification import annotation
from income_stream_forecaster.classification import devcorpus
from income_stream_forecaster import leakage
from income_stream_forecaster.classification import schema
from income_stream_forecaster.classification import taxonomy

SKIP_DIRS = {'.git','__pycache__','.pytest_cache','docs','.venv','.venvs'}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_line(path, name):
    return f'{sha256_bytes(Path(path).read_bytes())} *{name}\n'


def verify_manifest(manifest, base):
    errors = []
    for line in Path(manifest).read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None,1)
        name = name.lstrip('*')
        p = Path(base)/name
        if not p.exists():
            errors.append(f'{name}: missing')
        elif sha256_bytes(p.read_bytes()) != digest.lower():
            errors.append(f'{name}: sha256 differs')
    return errors


def verify_bare_hash(hash_file, target):
    return Path(hash_file).read_text(encoding='utf8').split()[0].lower() == sha256_bytes(Path(target).read_bytes())


def isolation_scan(root, reserved):
    root, found = Path(root), []
    hashes = {r['sha256']:r['id'] for r in reserved if r.get('sha256')}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for f in sorted(filenames):
            p = Path(dirpath)/f
            rel = p.relative_to(root).as_posix()
            if rel == 'dev_corpus/reserved.json':
                continue
            for r in reserved:
                if any(pat.casefold() in rel.casefold() for pat in r['url_patterns']):
                    found.append(f'{rel}: path matches reserved dataset {r["id"]}')
            if hashes:
                h = sha256_bytes(p.read_bytes())
                if h in hashes:
                    found.append(f'{rel}: content matches reserved dataset {hashes[h]}')
    return sorted(found)


REQUIRED_RESERVED = ('moneydata','dodatathings-v2')


def registry_errors(reserved):
    """The reserved registry must name every reserved dataset with patterns (and MoneyData's hash)."""
    by = {r.get('id'):r for r in reserved}
    errors = [f'reserved registry lacks {i}' for i in REQUIRED_RESERVED if i not in by]
    for i in REQUIRED_RESERVED:
        if i in by and not by[i].get('url_patterns'):
            errors.append(f'{i} has no url patterns')
    if 'moneydata' in by and not by['moneydata'].get('sha256'):
        errors.append('moneydata has no sha256')
    return errors


def _count(values):
    return dict(sorted(Counter(values).items()))


def _key(x):
    return x.source_id,x.account_id,x.transaction_id


def _coverage(rows, labels, depository_only=True):
    inflows = {_key(t) for t in rows if t.amount_cents > 0 and (t.account_type == 'depository' or not depository_only)}
    keys = [_key(a) for a in labels]
    errors = [f'{len(inflows-set(keys))} inflows have no label'] if inflows-set(keys) else []
    if len(keys) != len(set(keys)):
        errors.append(f'{len(keys)-len(set(keys))} inflows have more than one label')
    if set(keys)-inflows:
        errors.append(f'{len(set(keys)-inflows)} labels are not on a depository inflow')
    return errors


def _protection(root):
    errors = []
    for m,base in (('checksums/benchmark.sha256',root),('checksums/forecasting.sha256',root),
                   ('baseline/original/MANIFEST.sha256',root/'baseline'/'original')):
        if not (root/m).exists():
            errors.append(f'{m}: manifest missing')
        else:
            errors += [f'{m}: {e}' for e in verify_manifest(root/m,base)]
    if not ((root/'generator.sha256').exists() and verify_bare_hash(root/'generator.sha256',root/'src/income_stream_forecaster/data.py')):
        errors.append('generator.sha256 does not match data.py')
    return errors


def _rebuild(corpus_dir, manifest):
    with tempfile.TemporaryDirectory() as tmp:
        try:
            devcorpus.build(corpus_dir/'sources'/'plaid',corpus_dir/'labels'/'plaid_label_table.json',tmp,
                            manifest['plaid_commit'],manifest['retrieved_on'],manifest['annotator'])
        except ValueError as e:
            return [f'rebuild failed: {e}']
        return [f'{n} differs on rebuild' for n in
                ('transactions.jsonl','labels_retrospective.jsonl','sources.json','import_report.json')
                if (Path(tmp)/n).read_bytes() != (corpus_dir/n).read_bytes()]


def _fixtures(root, corpus_dir):
    errors = []
    for f in sorted((root/'src/income_stream_forecaster/fixtures').glob('*.json')):
        copy = corpus_dir/'sources'/'plaid'/'income'/f.name
        if not copy.exists() or copy.read_bytes() != f.read_bytes():
            errors.append(f'fixtures/{f.name} differs from the pinned copy')
    return errors


def _generator(n):
    sources = {s.source_id:s for s in devcorpus.generator_sources('2026-12-22')}
    rows, labels, per = [], [], {}
    for suite in ('standard','stress'):
        r_s, l_s = [], []
        for person in range(n):
            r, l = devcorpus.generator_rows(person,suite)
            r_s += r
            l_s += l
        per[suite] = {'transactions':len(r_s),'inflows':sum(t.amount_cents > 0 for t in r_s),
                      'labels':_count(a.label for a in l_s),
                      'inflow_templates':len({leakage.template(t.description) for t in r_s if t.amount_cents > 0})}
        rows += r_s
        labels += l_s
    errors = (schema.validate_transactions(rows,sources)+schema.check_roles(rows,sources)
              +annotation.validate_retrospective(labels,rows)+_coverage(rows,labels))
    return rows, labels, per, errors


def _overlap(rows, labels, grows, glabels):
    by_source = {}
    for t in rows:
        if t.amount_cents > 0:
            by_source.setdefault(t.source_id,set()).add(leakage.template(t.description))
    ids = sorted(by_source)
    pairs = [(a,b) for i,a in enumerate(ids) for b in ids[i+1:]]
    vs = leakage.check(leakage.keys(rows,labels),leakage.keys(grows,glabels))
    return {'plaid_sources_with_inflows':len(ids),'plaid_source_pairs':len(pairs),
            'plaid_source_pairs_sharing_templates':sum(bool(by_source[a]&by_source[b]) for a,b in pairs),
            'plaid_vs_generator':vs}


def run_audit(root, generator_consumers=200, protection=True):
    root = Path(root)
    corpus_dir = root/'dev_corpus'
    c = devcorpus.load_corpus(corpus_dir)
    sources, rows, labels = c['sources'], c['transactions'], c['labels']
    report_dropped = json.loads((corpus_dir/'import_report.json').read_text(encoding='utf8'))['dropped']
    grows, glabels, gper, gerrors = _generator(generator_consumers)
    checks = {
        'protection':_protection(root) if protection else [],
        'source_files':devcorpus.verify_source_files(corpus_dir,sources),
        'sources_valid':schema.validate_sources(list(sources.values())),
        'transactions_valid':schema.validate_transactions(rows,sources),
        'roles':schema.check_roles(rows,sources),
        'reserved_urls':devcorpus.reserved_violations(list(sources.values()),c['reserved']),
        'labels_valid':annotation.validate_retrospective(labels,rows),
        'label_coverage':_coverage(rows,labels),
        'rebuild':_rebuild(corpus_dir,c['manifest']),
        'fixtures':_fixtures(root,corpus_dir),
        'generator':gerrors,
        'isolation':registry_errors(c['reserved'])+isolation_scan(root,c['reserved']),
    }
    inflow_temps = {leakage.template(t.description) for t in rows if t.amount_cents > 0 and t.account_type == 'depository'}
    plaid = {'sources':len(sources),'consumers':len({t.consumer_id for t in rows}),
             'accounts':len({(t.source_id,t.account_id) for t in rows}),'transactions':len(rows),
             'dropped_rows':len(report_dropped),
             'depository_inflows':sum(t.amount_cents > 0 and t.account_type == 'depository' for t in rows),
             'labelled_inflows':len(labels),'labels':_count(a.label for a in labels),
             'groups':_count(taxonomy.LABELS[a.label].group for a in labels),
             'channels':_count(a.channel or 'none' for a in labels),
             'confidence':_count(a.confidence for a in labels),'evidence':_count(a.evidence for a in labels),
             'ambiguity_reasons':_count(a.ambiguity_reason for a in labels if a.ambiguity_reason),
             'canonical_payers':len({leakage.canonical_payer(a.payer_id) for a in labels if a.payer_id}),
             'streams':len({a.stream_id for a in labels if a.stream_id}),
             'inflow_templates':len(inflow_temps),
             'inflow_template_families':len(set(leakage.families(inflow_temps).values())),
             'date_range':[min(t.posted_on for t in rows),max(t.posted_on for t in rows)]}
    plaid['populations'] = {}
    for pop in ('consumer','business'):
        prow, plab = devcorpus.population(c,pop)
        plaid['populations'][pop] = {'sources':sum(s.population == pop for s in sources.values()),
                                     'transactions':len(prow),'labelled_inflows':len(plab),
                                     'groups':_count(taxonomy.LABELS[a.label].group for a in plab)}
    return {'checks':{k:{'errors':v,'ok':not v} for k,v in checks.items()},
            'plaid':plaid,
            'generator':{'consumers_per_suite':generator_consumers,'suites':gper},
            'overlap':_overlap(rows,labels,grows,glabels),
            'reserved':[{'id':r['id'],'role':r['role'],'access':r['access']} for r in c['reserved']]}


def _table(d):
    return '\n'.join(['| | count |','|---|---:|']+[f'| `{k}` | {v} |' for k,v in d.items()])


def render_md(r):
    p, o, g = r['plaid'], r['overlap'], r['generator']
    lines = ['# Development data audit','',
             'Generated by `uv run --locked income-audit`. Counts only; no descriptions.','',
             '## Checks','','| check | result |','|---|---|']
    lines += [f'| {k} | {"pass" if v["ok"] else "FAIL: "+"; ".join(v["errors"][:3])} |' for k,v in r['checks'].items()]
    lines += ['','## Plaid development corpus','',
              f'{p["sources"]} config files, {p["consumers"]} consumers, {p["accounts"]} accounts, '
              f'{p["transactions"]} transactions ({p["dropped_rows"]} zero-amount row dropped), '
              f'{p["depository_inflows"]} depository inflows, {p["labelled_inflows"]} labelled. '
              f'Dates {p["date_range"][0]} to {p["date_range"][1]} (rolled forward by Plaid, not real).','',
              f'{p["canonical_payers"]} canonical payers, {p["streams"]} streams, {p["inflow_templates"]} inflow templates '
              f'in {p["inflow_template_families"]} families (trigram Jaccard 0.85).','',
              '### Populations','','Business-account fixtures are kept out of the primary consumer population.','',
              '| population | sources | transactions | labelled inflows |','|---|---:|---:|---:|']
    lines += [f'| {k} | {v["sources"]} | {v["transactions"]} | {v["labelled_inflows"]} |' for k,v in p['populations'].items()]
    lines += ['',
              '### Labels','',_table(p['labels']),'','### Groups','',_table(p['groups']),'',
              '### Confidence','',_table(p['confidence']),'','### Evidence','',_table(p['evidence']),'',
              '### Ambiguity reasons','',_table(p['ambiguity_reasons']),'',
              f'## Frozen generator, development consumers 0-{g["consumers_per_suite"]-1}','',
              '| suite | transactions | inflows | inflow templates |','|---|---:|---:|---:|']
    lines += [f'| {s} | {v["transactions"]} | {v["inflows"]} | {v["inflow_templates"]} |' for s,v in g['suites'].items()]
    vs = o['plaid_vs_generator']
    lines += ['','## Overlap inside development (diagnostic, expected)','',
              f'- Plaid source pairs sharing at least one inflow template: {o["plaid_source_pairs_sharing_templates"]} '
              f'of {o["plaid_source_pairs"]}. Plaid consumers are therefore not independent of each other.',
              f'- Plaid vs generator: {vs["shared_templates"]} shared templates, {vs["shared_families"]} shared families, '
              f'{vs["near_duplicates"]} near-duplicate generator templates, {vs["shared_payers"]} shared payers.','',
              '## Reserved sources (never read here)','']
    lines += [f'- `{x["id"]}`: {x["role"]}, access {x["access"]}' for x in r['reserved']]
    return '\n'.join(lines)+'\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generator-consumers',type=int,default=200)
    args = ap.parse_args()
    root = Path.cwd()
    r = run_audit(root,args.generator_consumers)
    (root/'dev_corpus'/'audit.json').write_text(json.dumps(r,indent=1,sort_keys=True)+'\n',encoding='utf8',newline='\n')
    (root/'dev_corpus'/'audit.md').write_text(render_md(r),encoding='utf8',newline='\n')
    failed = [k for k,v in r['checks'].items() if not v['ok']]
    print('audit:','FAIL '+', '.join(failed) if failed else 'all checks pass')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
