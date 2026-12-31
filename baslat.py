"""Deney Dedektifi • Yerel arayüz."""
import json, threading, webbrowser
import os,subprocess,sys
from dogrulama import digest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from inceleme import source_lines
from karar import run


ROOT=Path(__file__).resolve().parent
LOCK=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def send(self,status,mime,raw):
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(raw)
    def reply(self,status,obj):
        self.send(status,'application/json',json.dumps(obj,ensure_ascii=False).encode())
    def do_GET(self):
        if self.path=='/':return self.send(200,'text/html',(ROOT/'index.html').read_bytes())
        if self.path=='/deneyler':return self.send(200,'application/json',(ROOT/'ornekler/deneyler.json').read_bytes())
        if self.path=='/ornek':return self.send(200,'text/plain',(ROOT/'ornekler/iki_sizinti.py').read_bytes())
        self.send_error(404)
    def do_POST(self):
        host=self.headers.get('Host','')
        if self.path not in ('/incele','/deney'):return self.reply(404,{'error':'Adres bulunamadı.'})
        if host not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}') or self.headers.get('Origin') not in (None,'http://'+host):
            return self.reply(403,{'error':'Yerel adres gerekli.'})
        if self.headers.get_content_type()!='application/json':return self.reply(415,{'error':'JSON gerekli.'})
        if not LOCK.acquire(blocking=False):return self.reply(429,{'error':'Devam eden inceleme var.'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<60000:raise ValueError("İstek boyutu uygun değil.")
            obj=json.loads(self.rfile.read(n))
            if not isinstance(obj,dict):raise ValueError("Nesne bekleniyor.")
            src=obj.get('code')
            source_lines(src)
            if self.path=='/deney':
                info=run(src,'local')['experiment']
                if not info:raise ValueError('Yalnızca kayıtlı test örnekleri çalıştırılabilir.')
                python=os.environ.get('DENEY_PYTHON',sys.executable)
                proc=subprocess.run([python,'-B','-X','utf8','tek.py',info['id']],cwd=ROOT,
                    capture_output=True,timeout=40,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                result=json.loads(proc.stdout)
                if digest(src)!=result.pop('source_hash'):raise ValueError('Örnek kod değişti.')
            else:result=run(src,obj.get('mode','local'))
            self.reply(200,result)
        except (RecursionError,ValueError,SyntaxError) as e:
            self.reply(400,{'error':str(e)[:200]})
        except Exception as e:self.reply(500,{'error':'İşlem tamamlanamadı. '+type(e).__name__})
        finally:LOCK.release()
if __name__=='__main__':
    os.chdir(ROOT)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as srv:
        url=f'http://127.0.0.1:{srv.server_port}'
        print(url,flush=True)
        threading.Timer(.4,webbrowser.open,args=(url,)).start()
        try:srv.serve_forever()
        except KeyboardInterrupt:pass

