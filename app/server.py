# -*- coding: utf-8 -*-
"""
方向A 本地问答服务（标准库 http.server，零依赖）。

    GET  /            问答页面
    POST /api/ask     {"question": "...", "mode": "hybrid", "topk": 8, "refine": false}
    GET  /api/stats   语料与索引规模

启动：python app/server.py   → http://127.0.0.1:8765
"""
import os
import json
import sys
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from qa_engine import answer
from retriever import Retriever

PORT = 8765
INDEX = os.path.join(ROOT, "index", "inverted.pkl")
_r = None


def get_retriever():
    global _r
    if _r is None:
        _r = Retriever(INDEX)
    return _r


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _html(self):
        p = os.path.join(ROOT, "app", "index.html")
        data = open(p, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._html()
        elif self.path == "/api/stats":
            r = get_retriever()
            self._send(200, {
                "docs": r.N,
                "tokens": len(r.inv),
                "companies": r.companies,
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/ask":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            q = body.get("question", "").strip()
            if not q:
                self._send(400, {"error": "empty question"})
                return
            res = answer(
                q,
                topk=int(body.get("topk", 8)),
                mode=body.get("mode", "hybrid"),
                refine=bool(body.get("refine", False)),
            )
            self._send(200, res)
        except Exception as e:
            self._send(500, {"error": str(e)})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"方向A 问答服务已启动：http://127.0.0.1:{PORT}")
    srv.serve_forever()
