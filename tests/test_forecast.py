from income_stream_forecaster.data import Event
from income_stream_forecaster.forecast import snapshot, identify, schedule, predict

def deposit(day):
    return Event('a',str(day),day,day,100,'PAYROLL ATLAS')

def test_asof():
    row=deposit(80)
    later=row._replace(available=101,amount=500)
    assert snapshot([row,row,later,deposit(110)],100,90)==[row]
    assert snapshot([later,row],101,90)==[later]
    assert not snapshot([row,row._replace(status='removed',available=90)],100,90)
    assert not snapshot([row._replace(status='pending')],100,90)

def test_classifier():
    assert identify(deposit(1)) == 'ATLAS'
    for name in ['PAYROLL REFUND','TRANSFER PAYROLL','LOAN','DIRECT DEP REVERSAL']:
        assert identify(deposit(1)._replace(description=name)) is None

def test_dates():
    assert schedule([1,15,29,43],55)==3
    assert schedule([1,15,32,46],59)==2
    assert schedule([1,32,61,92],92)==1
    assert schedule([1,8,15],15) is None

def test_amounts():
    assert predict([],60,60)==(0,0,0)
    assert predict([(deposit(52),'x')],60,60)==(100,50,50)
    assert predict([(deposit(d),'x') for d in (1,15,29,43)],55,55)[2]==300
