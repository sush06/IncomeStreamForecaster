"""The MoneyData inspector reports metadata only. It must never emit description text."""
import json
import zipfile
from pathlib import Path
import pytest
from income_stream_forecaster.experiments import moneydata_inspect as mi

SHEET = '''<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{rows}</sheetData></worksheet>'''


def cell(ref, value):
    if isinstance(value, str):
        return f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>'
    return f'<c r="{ref}"><v>{value}</v></c>'


def workbook(path, rows):
    xml_rows = ''.join('<row r="%d">%s</row>' % (i+1, ''.join(cell(f'{"ABCDEFGH"[j]}{i+1}', v)
                       for j,v in enumerate(r) if v is not None)) for i,r in enumerate(rows))
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('xl/workbook.xml','<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                   'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   '<sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr('xl/worksheets/sheet1.xml',SHEET.format(rows=xml_rows))


SECRET = ['ACME PAYROLL 123', 'TESCO STORES 4471', 'J SMITH RENT']
ROWS = [['Transaction Date','Transaction Type','Transaction Description','Debit Amount','Credit Amount','Balance','Category'],
        [42186,'BGC',SECRET[0],None,1500,2500,'Income'],      # 2015-07-01
        [42187,'DEB',SECRET[1],40,None,2460,'Groceries'],
        [42190,'SO',SECRET[2],600,None,1860,'Rent'],
        [42400,'DEB',SECRET[1],60,None,1800,'Groceries']]


@pytest.fixture
def book(tmp_path):
    path = tmp_path/'m.xlsx'
    workbook(path,ROWS)
    return path


def test_reads_sheets_and_rows(book):
    sheets = mi.read_xlsx(book)
    assert list(sheets) == ['Data']
    assert sheets['Data'][0] == ROWS[0] and sheets['Data'][2][2] == SECRET[1]


def test_excel_serial_dates():
    assert mi.excel_date(42186) == '2015-07-01'


def test_balance_continuity_detects_a_single_running_account():
    debit, credit, balance = [None,40,600,60], [1500,None,None,None], [2500,2460,1860,1800]
    assert mi.continuity(debit,credit,balance) == 1.0
    assert mi.continuity(debit,credit,[2500,2460,9999,1800]) == pytest.approx(1/3)


def test_report_never_contains_descriptions(book):
    report = mi.inspect(book, published_sha256=None)
    text = json.dumps(report)
    assert not any(s in text for s in SECRET)
    assert report['rows'] == 4
    assert report['columns'] == ROWS[0]
    assert report['roles']['description'] == 'Transaction Description'
    assert report['description_profile']['distinct'] == 3
    assert report['date_range'] == ['2015-07-01','2016-01-31']
    assert report['balance_continuity'] == 1.0
    assert report['credit_rows'] == 1 and report['debit_rows'] == 3


def test_category_names_are_listed_without_counts(book):
    report = mi.inspect(book, published_sha256=None)
    assert report['category_values'] == ['Groceries','Income','Rent']
    assert 'category_counts' not in report


def test_redaction_removes_any_line_quoting_the_data():
    text = 'About the data\nexample: ACME PAYROLL 123 was paid\nend'
    assert mi.redact(text, SECRET) == 'About the data\n[line redacted: quotes dataset text]\nend'


def test_hash_mismatch_is_reported(book):
    report = mi.inspect(book, published_sha256='0'*64)
    assert report['sha256_matches_published'] is False
