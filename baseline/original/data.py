"""Day 1 is January 1, 2024. Observed history starts AFTER start."""
import json
import math
import random
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
EPOCH = date(2023, 12, 31).toordinal()
DATES = [date.fromordinal(EPOCH+i) for i in range(548)]
CONFIG = dict(seed=21427, stress_seed=97133, consumers=10000,
              development_end=6000, calibration_end=8000, months=18,
              standard=dict(jitter=.12, miss=.025, partial=.04, stop=.09),
              stress=dict(jitter=.38, miss=.13, partial=.16, stop=.32))
# Target days 277..366, 367..456, 457..546.
CUTS = dict(dev=[276,306,336], calibration=[366,396,426], test=[456,486,516])


class Event(NamedTuple):
    account: str
    uid: str
    day: int
    available: int
    amount: int
    description: str
    status: str = 'posted'
    currency: str = 'USD'


def cents(raw):
    return -int(Decimal(str(raw))*100)


def fixtures():
    rows = []
    for path in sorted((ROOT/'fixtures').glob('bank_income*.json')):
        config = json.loads(path.read_text(encoding='utf8'), parse_float=Decimal)
        for i, account in enumerate(config['override_accounts']):
            for j, tx in enumerate(account.get('transactions', [])):
                day = date.fromisoformat(tx['date_posted']).toordinal()-EPOCH
                assert tx['currency'] == 'USD'
                rows.append(Event(f'{path.stem}-{i}', str(j), day, day,
                                  cents(tx['amount']), tx['description']))
    return rows


def coverage(cut, start, gaps):
    days = cut-max([start]+[g for g in gaps if g <= cut])
    if any(cut < g <= cut+30 for g in gaps):
        return days, 'target'
    return days, 'history' if days < 30 else 'ok'


def generate(person, suite):
    stress = suite == 'stress'
    p = CONFIG[suite]
    rng = random.Random(CONFIG['stress_seed' if stress else 'seed']+person)
    cohort = rng.choice(['salary','gig','mixed'])
    first = CUTS['dev' if person < 6000 else 'calibration' if person < 8000 else 'test'][0]
    start = first-rng.randint(10,75) if rng.random()<.26 else 0
    gaps = [rng.randint(first-60,first+90)] if rng.random()<.24 else []
    events, labels = [], {}

    def add(day, amount, name, payer=None, account='checking'):
        if 1 <= day <= 547:
            uid = str(len(events))
            events.append(Event(account,uid,day,day+int(rng.random()<.03),round(amount),name))
            if payer:
                labels[(account,uid)] = payer

    if cohort != 'gig':
        for job in range(1+int(rng.random()<.18)):
            cadence = rng.choice([7,14,0,1])
            pay = rng.randint(50000,260000)
            offset = rng.randrange(cadence or 1)
            stop = rng.randint(first-35,first+70) if rng.random()<p['stop'] else 999
            raise_day = rng.randint(170,510)
            employer = ['Atlas Health','Atlas Health Services'][job]
            for day, dt in enumerate(DATES[1:],1):
                due = day%cadence == offset if cadence>1 else dt.day in ([1,15] if not cadence else [1])
                if not due or day>=stop or rng.random()<p['miss']:
                    continue
                shift = rng.choice([-1,1])*rng.randint(2,5) if rng.random()<p['jitter'] else 0
                amount = pay*rng.uniform(.97,1.03)*(1.09 if day>=raise_day else 1)
                if rng.random()<p['partial']:
                    amount *= .5
                if rng.random()<.04:
                    amount *= 1.6
                name = rng.choice(['PAYROLL ','Direct Dep '])+employer
                if stress and rng.random()<.32:
                    name = 'ACH ATLS HLT '+str(job)
                add(day-max(0,dt.weekday()-4)+shift,amount,name,employer)

    if cohort != 'salary':
        for payer in ['RideNow','RideNow Delivery'][:rng.randint(1,2)]:
            for day in range(1,548,7):
                if rng.random()<(.43 if stress else .2):
                    continue
                amount = rng.randint(5000,85000)*(1+.35*math.sin(day/58))
                prefix = 'ACH CREDIT ' if stress and rng.random()<.4 else 'PAYOUT '
                add(day+rng.randint(0,5),amount,prefix+payer,payer)
    for day in range(5,547,14):
        add(day,-rng.randint(2000,40000),'CARD PURCHASE')
        add(day,21000,'TRANSFER FROM SAVINGS')
        add(day,-21000,'TRANSFER TO CHECKING',account='savings')
        # Only the receiving leg is visible for external transfers.
        if rng.random()<(.55 if stress else .18):
            add(day+1,rng.randint(10000,140000),rng.choice([
                'VENMO CASHOUT','REFUND PAYROLL ATLAS','PAYOUT WALLET' if stress else 'LOAN',
                'DIRECT DEP REVERSAL']))
    return cohort,start,gaps,sorted(events,key=lambda e:e.day),labels
