"""Single-user local web app. Never serve the data or model directories."""
import argparse
import csv
import io
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MAX_ROWS = 500
MAX_BYTES = 2_000_000


def parse_input(payload):
    if not isinstance(payload, dict):
        raise ValueError('请求应为 JSON 对象')
    if 'csv' in payload:
        if not isinstance(payload['csv'], str):
            raise ValueError('请上传 UTF-8 编码的 CSV')
        reader = csv.DictReader(io.StringIO(payload['csv'].lstrip('\ufeff'), newline=''), strict=True)
        if not reader.fieldnames or reader.fieldnames.count('text') != 1:
            raise ValueError('请在第一行设置唯一的 text 列')
        texts = []
        for row in reader:
            if None in row:
                raise ValueError(f'第 {reader.line_num} 行列数异常，请检查逗号与引号')
            texts.append(row.get('text'))
            if len(texts) > MAX_ROWS:
                raise ValueError('请将文件拆分为每批最多 500 条')
    else:
        texts = [payload.get('text')]
    if not texts:
        raise ValueError('文件中没有评论')
    for i, text in enumerate(texts, 1):
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise ValueError(f'第 {i} 条评论为空或超过 4,000 字符')
        text.encode('utf-8')
    return texts


def analyze(model, texts):
    lengths = model.lengths(texts)
    scores = model.scores(texts)
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in scores):
        raise RuntimeError('Invalid probabilities')
    return [{'index':i, 'text':s, 'negative':p, 'tokens':n}
            for i,(s,p,n) in enumerate(zip(texts,scores,lengths,strict=True),1)]


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, data, mime='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        host = self.headers.get('Host','')
        if host not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'):
            return False
        return self.headers.get('Origin','http://'+host) == 'http://'+host

    def do_GET(self):
        if not self.local():
            return self.reply(403,{})
        path = urlsplit(self.path).path
        if path == '/health':
            return self.reply(200, {'app':'tingping-rbt3', 'ready':True})
        if path in ('/compare', '/compare.html'):
            content = (ROOT/'report_demo'/'compare.html').read_bytes().replace(b'http://127.0.0.1:8765/', b'/')
            return self.reply(200,content,'text/html; charset=utf-8')
        if path == '/':
            return self.reply(200,(ROOT/'console.html').read_bytes(),'text/html; charset=utf-8')
        if path == '/sample.csv':
            return self.reply(200,'text\r\n前台服务很耐心，下次还会来。\r\n夜里隔音太差，几乎没有睡着。\r\n'.encode('utf-8-sig'),'text/csv;charset=utf-8')
        return self.reply(404,{})

    def do_POST(self):
        if not self.local() or self.path != '/predict' or self.headers.get_content_type() != 'application/json':
            return self.reply(403,{})
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= MAX_BYTES:
                raise ValueError('请求内容不可为空或超过 2 MB')
            texts = parse_input(json.loads(self.rfile.read(size).decode()))
        except (csv.Error, ValueError, RecursionError) as exc:
            return self.reply(400, {'error':str(exc)[:100]})
        if not self.server.busy.acquire(blocking=False):
            return self.reply(429, {'error':'模型正在处理另一批评论，请稍后再试'})
        try:
            rows = analyze(self.server.model,texts)
        except Exception:
            return self.reply(500, {'error':'推理失败，请核对本地模型并重启服务'})
        finally:
            self.server.busy.release()
        self.reply(200,{'rows':rows})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'output/grouped/best')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--open',action='store_true')
    args = parser.parse_args()
    if not (args.checkpoint/'model.safetensors').is_file():
        parser.error('未找到微调权重。请先训练，或用 --checkpoint 指向 best 文件夹。')
    if args.open:
        from http.client import HTTPConnection,HTTPException
        existing = HTTPConnection('127.0.0.1',args.port,timeout=2)
        try:
            existing.request('GET','/health')
            response = existing.getresponse()
            if response.status==200 and json.loads(response.read(256)).get('app')=='tingping-rbt3':
                url = f'http://127.0.0.1:{args.port}/'
                print('服务已经启动，直接打开网页', url, flush=True)
                webbrowser.open(url)
                return
        except (OSError,ValueError,AttributeError,HTTPException):
            pass
        finally:
            existing.close()
    print('正在加载本机模型，请稍候。网页打开后请保留本窗口。', flush=True)
    from inference import Classifier
    try:
        server = ThreadingHTTPServer(('127.0.0.1',args.port), Handler)
    except OSError as error:
        if not args.open or getattr(error,'winerror',None) != 10048:
            raise
        server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
    server.model = Classifier(args.checkpoint)
    server.busy = threading.Lock()
    url = f'http://127.0.0.1:{server.server_port}/'
    print(url,flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
