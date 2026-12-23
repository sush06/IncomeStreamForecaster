"""Metadata-only inspection of MoneyData, the reserved real-text evaluation source (E1).

Usage: python moneydata_inspect.py <path-to-xlsx> [published-sha256]

MoneyData is reserved for frozen evaluation, so this script never prints
descriptions or other free text. It reports structure, counts, date range,
bank transaction-type codes, category names (without counts) and whether
running balances form one continuous account. Keep the file outside the
development tree.
"""
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import date, timedelta
from xml.etree import ElementTree as ET

NS = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
      'p':'http://schemas.openxmlformats.org/package/2006/relationships'}
ROLES = dict(date='date', type='type', description='desc', debit='debit', credit='credit',
             balance='balance', category='categ')
LISTABLE = ('type','category')      # code-like values that are safe to list


def _col(ref):
    n = 0
    for ch in re.match(r'[A-Z]+',ref).group():
        n = n*26+ord(ch)-64
    return n-1


def read_xlsx(path):
    """Return {sheet name: rows}, each row a list of str/float/None. Stdlib only."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',NS):
                shared.append(''.join(t.text or '' for t in si.iter(f'{{{NS["m"]}}}t')))
        rels = {r.get('Id'):r.get('Target') for r in
                ET.fromstring(z.read('xl/_rels/workbook.xml.rels')).findall('p:Relationship',NS)}
        out = {}
        for sheet in ET.fromstring(z.read('xl/workbook.xml')).find('m:sheets',NS):
            target = rels[sheet.get(f'{{{NS["r"]}}}id')].lstrip('/')
            target = target if target.startswith('xl/') else 'xl/'+target
            rows = []
            for row in ET.fromstring(z.read(target)).iter(f'{{{NS["m"]}}}row'):
                values = {}
                for c in row.findall('m:c',NS):
                    kind, v = c.get('t'), c.find('m:v',NS)
                    if kind == 'inlineStr':
                        value = ''.join(t.text or '' for t in c.iter(f'{{{NS["m"]}}}t'))
                    elif v is None:
                        continue
                    elif kind == 's':
                        value = shared[int(v.text)]
                    elif kind in ('str','b','e'):
                        value = v.text
                    else:
                        value = float(v.text)
                        value = int(value) if value.is_integer() else value
                    values[_col(c.get('r'))] = value
                width = max(values)+1 if values else 0
                rows.append([values.get(i) for i in range(width)])
            out[sheet.get('name')] = rows
    return out


def excel_date(serial):
    return (date(1899,12,30)+timedelta(days=int(serial))).isoformat()


def _num(x):
    if x in (None,''):
        return 0.0
    try:
        return float(str(x).replace(',','').replace('£','').replace('$',''))
    except ValueError:
        return None


def continuity(debit, credit, balance, newest_first=False):
    """Share of consecutive rows whose balance change equals credit - debit."""
    ok = total = 0
    for i in range(1,len(balance)):
        prev, cur, j = (i-1,i,i) if not newest_first else (i,i-1,i-1)
        b0, b1, d, c = _num(balance[prev]),_num(balance[cur]),_num(debit[j]),_num(credit[j])
        if None in (b0,b1,d,c):
            continue
        total += 1
        ok += abs(b0+c-d-b1) < 0.005
    return ok/total if total else None


def redact(text, secrets):
    secrets = [s for s in secrets if s and len(s) >= 4]
    return '\n'.join('[line redacted: quotes dataset text]' if any(s in line for s in secrets) else line
                     for line in text.split('\n'))


def _dates(values):
    out = []
    for v in values:
        if isinstance(v,(int,float)):
            out.append(excel_date(v))
        elif isinstance(v,str) and re.match(r'\d{4}-\d{2}-\d{2}',v):
            out.append(v[:10])
        elif isinstance(v,str) and re.match(r'\d{1,2}/\d{1,2}/\d{4}',v):
            d,m,y = v.split('/')[:3]
            out.append(f'{y[:4]}-{int(m):02d}-{int(d):02d}')
    return out


def inspect(path, published_sha256=None):
    digest = hashlib.sha256(open(path,'rb').read()).hexdigest()
    sheets = read_xlsx(path)
    name, rows = max(sheets.items(), key=lambda kv:len(kv[1]))
    header, body = [str(h) for h in rows[0]], [r+[None]*(len(rows[0])-len(r)) for r in rows[1:] if any(v is not None for v in r)]
    roles = {role:next((h for h in header if key in h.lower()),None) for role,key in ROLES.items()}
    column = lambda h:[r[header.index(h)] for r in body]
    report = dict(sha256=digest, sha256_matches_published=None if published_sha256 is None else digest==published_sha256,
                  sheets={n:len(r) for n,r in sheets.items()}, data_sheet=name, rows=len(body), columns=header, roles=roles)
    report['column_profile'] = {h:dict(nulls=sum(v in (None,'') for v in column(h)),
                                      distinct=len({v for v in column(h) if v not in (None,'')}),
                                      kinds=dict(Counter(type(v).__name__ for v in column(h) if v not in (None,''))))
                                for h in header}
    if roles['date']:
        dates = sorted(_dates(column(roles['date'])))
        report['date_range'] = [dates[0],dates[-1]] if dates else None
        report['rows_per_year'] = dict(sorted(Counter(d[:4] for d in dates).items()))
        report['file_order'] = ('ascending' if dates==_dates(column(roles['date'])) else
                                'descending' if dates[::-1]==_dates(column(roles['date'])) else 'mixed')
    for role in LISTABLE:
        if roles[role]:
            report[f'{role}_values'] = sorted({str(v) for v in column(roles[role]) if v not in (None,'')})
    if roles['description']:
        text = [str(v) for v in column(roles['description']) if v not in (None,'')]
        report['description_profile'] = dict(nonempty=len(text), distinct=len(set(text)),
                                             mean_length=round(sum(map(len,text))/len(text),1) if text else None,
                                             share_with_digits=round(sum(any(ch.isdigit() for ch in t) for t in text)/len(text),3) if text else None)
    if roles['debit'] and roles['credit']:
        report['debit_rows'] = sum(_num(v) not in (None,0.0) for v in column(roles['debit']))
        report['credit_rows'] = sum(_num(v) not in (None,0.0) for v in column(roles['credit']))
        if roles['balance']:
            fwd = continuity(column(roles['debit']),column(roles['credit']),column(roles['balance']))
            rev = continuity(column(roles['debit']),column(roles['credit']),column(roles['balance']),newest_first=True)
            report['balance_continuity'] = max(x for x in (fwd,rev) if x is not None)
            report['balance_continuity_orders'] = dict(oldest_first=fwd,newest_first=rev)
    for h in header:
        if h not in [roles[r] for r in ROLES] and report['column_profile'][h]['kinds'].get('str'):
            report.setdefault('other_text_columns',[]).append(h)   # counts only; values withheld
    return report


if __name__ == '__main__':
    print(json.dumps(inspect(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else None),indent=2))
