import pytest
from income_stream_forecaster.experiments.link_inputs import select

def test_select():
    assert select([.95,.949],.95)==[True,False]
    with pytest.raises(ValueError):
        select([float('nan')],.95)
