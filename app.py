"""Single-user demo. Bind only to loopback and avoid storing complaint text."""
from http.server import HTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import json
import time
from route import Router

class Handler(BaseHTTPRequestHandler):
    def reply(self,status,mime,body):
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path=='/':
            return self.reply(200,'text/html',Path('index.html').read_bytes())
        self.send_error(404)

    def do_POST(self):
        if self.path!='/route':
            return self.send_error(404)
        if self.headers.get('Content-Type')!='application/json':
            return self.send_error(415)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=50000:
                return self.send_error(413)
            payload=json.loads(self.rfile.read(n))
            text=payload['text']
            if not isinstance(text,str) or len(text)>10000:
                raise ValueError()
        except (KeyError,ValueError,TypeError):
            return self.send_error(400)
        start=time.perf_counter()
        if payload.get('review') is True:
            data={'department':None,'stage':'Review','reason':'Flagged by operator'}
        else:
            data=router.route(text,limits)
        data['ms']=round((time.perf_counter()-start)*1000,1)
        self.reply(200,'application/json',json.dumps(data).encode())

if __name__=='__main__':
    limits=json.loads(Path('models/thresholds.json').read_text())
    router=Router()
    print('Open http://127.0.0.1:8080')
    HTTPServer(('127.0.0.1',8080),Handler).serve_forever()
