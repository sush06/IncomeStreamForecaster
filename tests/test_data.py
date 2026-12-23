from income_stream_forecaster.data import fixtures, generate, coverage, cents

def test_inputs():
    rows = fixtures()
    assert len(rows) == 139
    assert cents(-5500) == 550000 and cents(1745.32) == -174532
    assert any(r.amount == 550000 for r in rows)

def test_seed():
    assert generate(20, 'standard') == generate(20, 'standard')
    assert generate(20, 'standard') != generate(20, 'stress')

def test_observation():
    assert coverage(100, 10, []) == (90, 'ok')
    assert coverage(100, 10, [100]) == (0, 'history')
    assert coverage(100, 10, [93]) == (7, 'history')
    assert coverage(100, 10, [130])[1] == 'target'
    assert coverage(100, 10, [131])[1] == 'ok'
