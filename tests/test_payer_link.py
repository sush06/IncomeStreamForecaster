import pytest
from income_stream_forecaster.data import Event
from income_stream_forecaster.classification.income_models import stream_key
from income_stream_forecaster.classification.payer_link import resolve


def deposits(names, amounts=None):
    return [Event("a", str(i), 1+i*14, 1+i*14, amounts[i] if amounts else 200000, name)
            for i,name in enumerate(names)]


@pytest.mark.parametrize("method", ["exact","fuzzy","tfidf","behavior","hybrid"])
def test_aligned_and_deterministic(method):
    rows = deposits(["New Moon", "Green Co", "New Moon"])
    ids = resolve(rows, method)
    assert len(ids) == 3 and ids[0] == ids[2]
    assert ids == resolve(rows, method)
    assert resolve([], method) == []


def test_exact_uses_classifier_template():
    rows = deposits(["PAYROLL New Moon", "New Moon Direct Dep"])
    assert resolve(rows,"exact") == [stream_key(r.description) for r in rows]


def test_hybrid_needs_identity_not_only_recurrence():
    rows = deposits(["PAYROLL Silver Lake", "DIRECT DEP SILVER LAKE",
                     "Silver Lake Logistics", "Green Co"])
    a,b,c,d = resolve(rows,"hybrid")
    assert a == b and len({a,c,d}) == 3


def test_conflicting_amounts_and_same_day():
    rows = deposits(["PAYROLL New Moon", "DIRECT DEP NEW MOON"], [10000,100000])
    assert len(set(resolve(rows,"hybrid"))) == 2
    rows[1] = rows[1]._replace(day=1, available=1, amount=10000)
    assert len(set(resolve(rows,"hybrid"))) == 2


def test_threshold_and_unknown():
    rows = deposits(["PAYROLL Riverstone", "DIRECT DEP RIVERSTONE"])
    assert len(set(resolve(rows,"hybrid",threshold=1))) == 2
    with pytest.raises(ValueError):
        resolve(rows,"invalid")

def test_no_bridge_merges():
    from income_stream_forecaster.classification.payer_link import _groups
    ids = _groups(("a","b","c"),{(0,1):.95,(1,2):.93,(0,2):.4},.75)
    assert ids["a"] == ids["b"] != ids["c"]
