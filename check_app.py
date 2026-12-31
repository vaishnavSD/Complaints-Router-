"""Smoke-test the local web interface with fictional data on an ephemeral port."""
import json
import threading
import urllib.request
from http.server import HTTPServer
from pathlib import Path
import app

app.router=app.Router()
app.limits=json.loads(Path('models/thresholds.json').read_text())
with HTTPServer(('127.0.0.1',0),app.Handler) as http:
    base='http://127.0.0.1:'+str(http.server_port)
    threading.Thread(target=http.serve_forever,daemon=True).start()
    assert b'Complaint routing lab' in urllib.request.urlopen(base).read()
    for text,flag,expected in [
        ('My mortgage servicer paid my property taxes twice from escrow and increased my monthly payment.',False,'Mortgage'),
        ('I paid my credit card bill in full, but my next statement still shows a late payment fee.',False,'Credit card'),
        ('Please call me.',True,None)]:
        data=json.dumps(dict(text=text,review=flag)).encode()
        request=urllib.request.Request(base+'/route',data,{'Content-Type':'application/json'})
        result=json.load(urllib.request.urlopen(request))
        assert result['department']==expected,result
        print(result)
    http.shutdown()
