# -*- coding: utf-8 -*-
"""把一次真实问答结果注入页面，生成用于截图的静态 HTML。"""
import os
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = os.path.join(ROOT, "app", "index.html")
EVAL = os.path.join(ROOT, "docs", "eval_A.json")
OUT = os.path.join(ROOT, "docs", "_shot.html")

q1 = json.load(open(EVAL, encoding="utf-8"))[0]
html = open(HTML, encoding="utf-8").read()

# 注入：静态 stats + 预置 Q1 结果 + 自动渲染
inject = """
<script>
const DEMO = __DATA__;
document.getElementById('stats').innerHTML = `
    <div class="stat"><b>7,042</b><span>文本块</span></div>
    <div class="stat"><b>11</b><span>上市银行</span></div>
    <div class="stat"><b>154,110</b><span>索引词项</span></div>
    <div class="stat"><b>2</b><span>检索通道</span></div>`;
HITS = DEMO.hits;
document.querySelectorAll('.step').forEach(e=>e.classList.add('on'));
document.getElementById('ans').className='ans';
document.getElementById('ans').innerHTML=fmtCite(DEMO.answer.replace(/</g,'&lt;'));
document.getElementById('ans').querySelectorAll('.cite').forEach(c=>c.onclick=()=>showHit(c.dataset.n));
document.getElementById('hitsBox').style.display='block';
document.getElementById('hits').innerHTML=HITS.map(h=>`<div class="hit" data-n="${h.idx}">
  <div class="meta">[${h.idx}] ${h.company} · 第${h.page}页 · ${h.chunk_id}</div>
  <div class="txt">${h.text.replace(/</g,'&lt;')}</div></div>`).join('');
document.getElementById('hits').querySelectorAll('.hit').forEach(e=>e.onclick=()=>showHit(e.dataset.n));
</script>
""".replace("__DATA__", json.dumps(q1, ensure_ascii=False))

html = html.replace("</body>", inject + "</body>")
open(OUT, "w", encoding="utf-8").write(html)
print("->", OUT)
