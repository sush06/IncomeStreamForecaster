"""Leakage checks between a development side and an evaluation side.

A side is the dict returned by keys(): consumer ids, canonical payers,
description templates of inflows, MinHash band hashes per template, and the date
range. check() compares two sides and returns COUNTS ONLY, so it can run against
a frozen corpus without showing its strings. hashed() turns a side into salted
hashes for storage next to a frozen corpus; check() then hashes the other side
with the same salt. Trigram sets are hashed gram by gram, so template families
(trigram Jaccard >= 0.85) are computed exactly on hashes and are always
enforced. Both sides must be complete (validate_side); check() refuses
otherwise. Note: with the salt known, short hashed trigrams can be enumerated,
so a hashed side must be stored under the same access control as its corpus.
"""
import hashlib
import re
from pathlib import Path

_DATE = re.compile(r'\b(?:\d{1,2}|x{1,2})/(?:\d{1,2}|x{1,2})(?:/(?:\d{2,4}|x{2,4}))?\b')
_TOKEN = re.compile(r'[a-z0-9]+')


def _token(tok):
    if len(tok) >= 2 and set(tok) == {'x'}:
        return '#'                                    # bank-masked run such as XXXX
    if len(tok) >= 6 and (any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok) or tok.count('x') >= 2):
        return '<id>'
    return re.sub(r'\d+','#',tok)


def template(description):
    s = _DATE.sub(' <date> ',description.casefold())
    s = _TOKEN.sub(lambda m:_token(m.group()),s)
    return ' '.join(s.split())


def _grams(s, n):
    return {s[i:i+n] for i in range(len(s)-n+1)} or {s}


def jaccard(a, b, n=3):
    x, y = _grams(a,n), _grams(b,n)
    return len(x&y)/len(x|y)


def _components(grams, threshold):
    """Union-find over items whose gram-set Jaccard reaches threshold. Root = smallest member."""
    items = sorted(grams)
    parent = {t:t for t in items}

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t
    for i,a in enumerate(items):
        ga = grams[a]
        for b in items[i+1:]:
            gb = grams[b]
            if len(ga&gb)/len(ga|gb) >= threshold:
                ra, rb = root(a), root(b)
                parent[max(ra,rb)] = min(ra,rb)
    return {t:root(t) for t in items}


def families(templates, threshold=0.85):
    """Union templates whose trigram Jaccard reaches threshold. Family id = smallest member."""
    return _components({t:_grams(t,3) for t in set(templates)},threshold)


def _h(text):
    return hashlib.blake2b(text.encode('utf8'),digest_size=8).hexdigest()


def band_hashes(text, shingle=5, perms=64, rows=4):
    """MinHash over character 5-grams, banded for locality-sensitive matching."""
    grams = _grams(text,shingle)
    sig = [min(int(_h(f'{i}:{g}'),16) for g in grams) for i in range(perms)]
    return {_h(f'band{b}:'+','.join(map(str,sig[b*rows:(b+1)*rows]))) for b in range(perms//rows)}


def canonical_payer(payer_id):
    return payer_id.rsplit(':',1)[-1].casefold().strip()


class IncompleteSide(ValueError):
    pass


PLAIN_FIELDS = ('consumers','payers','templates','bands','grams','first_date','last_date','salt')


def keys(rows, labels):
    dates = sorted(t.posted_on or t.available_on for t in rows)
    temps = {template(t.description) for t in rows if t.amount_cents > 0}
    return {'consumers':{t.consumer_id for t in rows},
            'payers':{canonical_payer(a.payer_id) for a in labels if a.payer_id},
            'templates':temps,
            'bands':{t:band_hashes(t) for t in temps},
            'grams':{t:_grams(t,3) for t in temps},
            'first_date':dates[0] if dates else None,
            'last_date':dates[-1] if dates else None,
            'salt':None}


def validate_side(side):
    """Errors that make a side unusable for a leakage check. Empty list = complete."""
    if not isinstance(side,dict):
        return ['side is not a mapping']
    fields = PLAIN_FIELDS+(('families',) if side.get('salt') is not None else ())
    errors = [f'missing field {f}' for f in fields if f not in side]
    if errors:
        return errors
    if not side['consumers']:
        errors.append('no consumers')
    if not side['templates']:
        errors.append('no inflow templates')
    if not (side['first_date'] and side['last_date']):
        errors.append('no date range')
    if set(side['templates'])-set(side['bands']):
        errors.append('templates without MinHash bands')
    if set(side['templates'])-set(side['grams']):
        errors.append('templates without trigram sets')
    if side['salt'] is not None and set(side['templates'])-set(side['families']):
        errors.append('templates without family identifiers')
    return errors


def _hash(salt, v):
    return hashlib.sha256(f'{salt}|{v}'.encode('utf8')).hexdigest()


def _salted(salt, values):
    return {_hash(salt,v) for v in values}


def hashed(side, salt, threshold=0.85):
    """Salted copy of a side. Trigram sets are hashed gram by gram, so Jaccard (and families) survive."""
    temp = {t:_hash(salt,t) for t in side['templates']}
    grams = {temp[t]:{_h(f'{salt}|{g}') for g in side['grams'][t]} for t in side['templates']}
    fam = _components(grams,threshold)
    return {'consumers':_salted(salt,side['consumers']),'payers':_salted(salt,side['payers']),
            'templates':set(temp.values()),'bands':{temp[t]:set(side['bands'][t]) for t in side['templates']},
            'grams':grams,'families':{t:_hash(salt,'family|'+r) for t,r in fam.items()},
            'first_date':side['first_date'],'last_date':side['last_date'],'salt':salt}


def check(dev, ev, threshold=0.85):
    """Compare two complete sides. Counts only. Raises IncompleteSide if either side is unusable."""
    for name,s in (('development side',dev),('evaluation side',ev)):
        errors = validate_side(s)
        if errors:
            raise IncompleteSide(f'{name}: '+'; '.join(errors))
    salt = ev['salt'] or dev['salt'] or 'plain-check'
    if dev['salt'] is not None and ev['salt'] is not None and dev['salt'] != ev['salt']:
        raise IncompleteSide('sides are hashed with different salts')
    d = dev if dev['salt'] is not None else hashed(dev,salt,threshold)
    e = ev if ev['salt'] is not None else hashed(ev,salt,threshold)
    shared = {k:len(d[k]&e[k]) for k in ('consumers','payers','templates')}
    grams = {**d['grams'],**e['grams']}
    comp = _components(grams,threshold)
    shared_families = len({comp[t] for t in d['templates']}&{comp[t] for t in e['templates']})
    dev_bands = set().union(*d['bands'].values())
    near = sum(bool(b&dev_bands) for b in e['bands'].values())
    temporal_ok = ev['first_date'] > dev['last_date']
    out = {'shared_consumers':shared['consumers'],'shared_payers':shared['payers'],
           'shared_templates':shared['templates'],'shared_families':shared_families,
           'near_duplicates':near,'temporal_ok':temporal_ok,
           'dev_templates':len(d['templates']),'eval_templates':len(e['templates'])}
    out['ok'] = not any(shared.values()) and shared_families == 0 and near == 0 and temporal_ok
    return out


def artifact_scan(paths, strings):
    """Count evaluation strings that appear in a candidate's rule, lexicon or prompt files."""
    needles = {s.casefold() for s in strings if s}
    found, files_hit = set(), 0
    for p in paths:
        text = Path(p).read_text(encoding='utf8',errors='replace').casefold()
        hit = {s for s in needles if s in text}
        found |= hit
        files_hit += bool(hit)
    return {'files_scanned':len(paths),'files_with_hits':files_hit,'strings_found':len(found)}
