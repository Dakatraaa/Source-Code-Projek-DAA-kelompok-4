"""Demo web lokal: bandingkan Greedy dan Dynamic Programming (DP) pada satu keputusan pengadaan.

Pemakaian:  python app.py        lalu buka http://localhost:8000  (browser terbuka otomatis)
            python app.py --port 8080
Memakai kode, data, dan fungsi evaluasi yang sama dengan run_all.py. Hanya memakai pustaka standar + pandas.
"""
import argparse, json, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pandas as pd
import run_all
from src.instances import load_instance
from src.solver import solve

LOCK = threading.Lock()
STATE = {}
CACHE = {}


def prepare():
    demand, actual = run_all.load_context()
    opt = pd.read_csv(ROOT / 'data/derived/optimization_dataset.csv')
    opt = opt[opt.split == 'testing']
    info = {(int(r.week_index), r.scenario_id, int(r.sku)): (int(r.demand_estimate), int(r.selling_price_integer)) for r in opt.itertuples()}
    STATE.update(demand=demand, actual=actual, info=info)


def base(week, scenario):
    key = (week, scenario)
    if key not in CACHE:
        data, meta = load_instance(ROOT, f'W{week}_{scenario}_relative_100', allow_testing=True)
        CACHE[key] = (data, int(meta['total_cost_integer']))
    return CACHE[key]


def run(week, scenario, mode, value):
    if week not in run_all.WEEKS or scenario not in run_all.SCENARIOS:
        raise ValueError('Minggu atau skenario tidak dikenal')
    data, total = base(week, scenario)
    if mode == 'persen':
        pct = float(value)
        if not 1 <= pct <= 100:
            raise ValueError('Modal relatif harus 1-100%')
        budget = int(total * int(round(pct * 100)) // 10000)       # setara total biaya x persen
    else:
        spd = float(value)
        if spd <= 0:
            raise ValueError('Modal harus positif')
        budget = int(round(spd * 100))
    inst = dict(data, budget_integer=budget)
    res = {}
    for a, tag in (('greedy', 'greedy'), ('dp_dense', 'dp')):
        t0 = time.perf_counter()
        out, _ = solve(inst, a)
        ms = (time.perf_counter() - t0) * 1000
        if out['status'] != 'SUCCESS':
            raise ValueError(f'Solver gagal: {out.get("error_message")}')
        h = run_all.historical(out['selected_skus'], week, scenario, out['cost_integer'], STATE['demand'], STATE['actual'])
        res[tag] = dict(skus=out['selected_skus'], profit=out['profit_integer'] / 100, cost=out['cost_integer'] / 100,
                        util=100 * out['cost_integer'] / budget, n=len(out['selected_skus']), ms=ms,
                        surplus=h['surplus'], sell_through=h['sell_through'], procured=h['procured'], unsold=h['unsold'],
                        capacity=out.get('capacity_reduced'))
    g, d = res['greedy'], res['dp']
    sg, sd = set(g['skus']), set(d['skus'])
    pk = []
    for it in data['items']:
        q, p = STATE['info'][(week, scenario, it['sku'])]
        pk.append(dict(sku=it['sku'], q=q, price=p / 100, cost=it['cost_integer'] / 100, profit=it['profit_integer'] / 100,
                       ratio=it['profit_integer'] / it['cost_integer'], greedy=it['sku'] in sg, dp=it['sku'] in sd))
    pk.sort(key=lambda x: -x['ratio'])
    return dict(week=week, scenario=scenario, budget=budget / 100, total_cost=total / 100, packages=pk, greedy=g, dp=d,
                diff=d['profit'] - g['profit'], gap=100 * (d['profit'] - g['profit']) / d['profit'] if d['profit'] else 0,
                only_dp=sorted(sd - sg), only_greedy=sorted(sg - sd))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        b = body if isinstance(body, bytes) else body.encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send(200, PAGE.replace('__WEEKS__', json.dumps(run_all.WEEKS)).replace('__SCEN__', json.dumps(run_all.SCENARIOS)), 'text/html; charset=utf-8')
        else:
            self.send(404, 'Tidak ditemukan', 'text/plain; charset=utf-8')

    def do_POST(self):
        if self.path != '/api/compare':
            return self.send(404, '{}', 'application/json')
        try:
            q = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            with LOCK:
                out = run(int(q['week']), str(q['scenario']), q.get('mode', 'persen'), q['value'])
            self.send(200, json.dumps(out), 'application/json; charset=utf-8')
        except Exception as e:                      # pesan ditampilkan di halaman
            self.send(400, json.dumps({'error': str(e)}), 'application/json; charset=utf-8')


PAGE = r'''<!doctype html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Greedy vs Dynamic Programming - Memilih Produk dengan Modal Terbatas</title>
<style>
:root{color-scheme:light;--bg:#f6f7f9;--card:#fff;--tx:#1d2430;--mut:#667085;--bd:#dfe3e8;--gr:#c2570c;--dp:#0b6bcb;--ok:#e7f6ec;--wn:#fdeedd;--ac:#0b6bcb}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--tx)}
header{padding:18px 24px;border-bottom:1px solid var(--bd);background:var(--card)}h1{margin:0;font-size:20px}header p{margin:4px 0 0;color:var(--mut);font-size:13px}
main{display:grid;grid-template-columns:300px 1fr;gap:18px;padding:18px 24px;max-width:1280px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px}
label{display:block;font-size:13px;color:var(--mut);margin:12px 0 4px}select,input[type=number]{width:100%;padding:8px;border:1px solid var(--bd);border-radius:6px;background:var(--bg);color:var(--tx);font:inherit}
input[type=range]{width:100%}.seg{display:flex;gap:6px}.seg label{display:flex;align-items:center;gap:4px;margin:0;color:var(--tx)}
button{width:100%;padding:10px;margin-top:14px;border:0;border-radius:8px;background:var(--ac);color:#fff;font:inherit;font-weight:600;cursor:pointer}
button.sec{background:transparent;color:var(--ac);border:1px solid var(--ac);margin-top:8px}button:disabled{opacity:.6;cursor:wait}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}.k{font-size:12px;color:var(--mut)}.v{font-size:20px;font-weight:700}
.g{color:var(--gr)}.d{color:var(--dp)}h2{font-size:16px;margin:0 0 8px}.bar{height:8px;background:var(--bd);border-radius:4px;overflow:hidden;margin:4px 0 10px}.bar i{display:block;height:100%}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid var(--bd);text-align:right}th:first-child,td:first-child{text-align:left}
tr.od td{background:var(--ok)}tr.og td{background:var(--wn)}.tw{max-height:420px;overflow:auto}.note{font-size:13px;color:var(--mut)}.err{color:#c62828;font-weight:600}
.msg{padding:10px 12px;border-radius:8px;background:var(--bg);border:1px solid var(--bd);margin-top:10px;font-size:14px}
</style></head><body>
<header><h1>Greedy vs Dynamic Programming: Memilih Produk yang Dibeli dengan Modal Terbatas</h1>
<p>SPD = satuan harga pada dataset. Untung adalah perkiraan, bukan laba asli.</p></header>
<main>
<section class="card"><h2>Pengaturan</h2>
<label>Minggu keputusan</label><select id="week"></select>
<label>Biaya beli produk</label><select id="scen"></select>
<label>Modal (uang yang tersedia)</label><div class="seg"><label><input type="radio" name="mode" value="persen" checked> Persen</label><label><input type="radio" name="mode" value="spd"> Nominal (SPD)</label></div>
<div id="m1"><input type="range" id="pct" min="5" max="100" step="5" value="90"><div class="k">Modal: <b id="pctv">90</b>% dari biaya beli semua produk</div></div>
<div id="m2" style="display:none"><input type="number" id="spd" min="1" step="100" value="20000" placeholder="Modal dalam SPD"></div>
<button id="go">Bandingkan</button><button id="demo" class="sec">Kasus menarik</button></section>
<section id="out"><div class="card"><p class="note">Atur pilihan di kiri, lalu tekan <b>Bandingkan</b>.</p></div></section>
</main>
<script>
const $=id=>document.getElementById(id);const f=(x,d=2)=>x.toLocaleString('id-ID',{minimumFractionDigits:d,maximumFractionDigits:d});
__WEEKS__.forEach(w=>$('week').add(new Option('Minggu '+w,w)));const SL={S1:'Seragam 50% dari harga jual',S2:'Seragam 60% dari harga jual',S3:'Seragam 70% dari harga jual',S4_42:'Acak 50-70% (pola 1)',S4_123:'Acak 50-70% (pola 2)',S4_2026:'Acak 50-70% (pola 3)',S5_42:'Acak 40-80% (pola 1)',S5_123:'Acak 40-80% (pola 2)',S5_2026:'Acak 40-80% (pola 3)'};
__SCEN__.forEach(s=>$('scen').add(new Option(SL[s]||s,s)));
$('pct').oninput=()=>$('pctv').textContent=$('pct').value;
document.querySelectorAll('[name=mode]').forEach(r=>r.onchange=()=>{const p=document.querySelector('[name=mode]:checked').value=='persen';$('m1').style.display=p?'':'none';$('m2').style.display=p?'none':''});
async function run(demo){const mode=document.querySelector('[name=mode]:checked').value;const body={week:+$('week').value,scenario:$('scen').value,mode,value:mode=='persen'?$('pct').value:$('spd').value};
 $('go').disabled=$('demo').disabled=true;$('go').textContent='Menghitung...';
 try{const r=await fetch('/api/compare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const j=await r.json();if(j.error){$('out').innerHTML='<div class="card err">'+j.error+'</div>';}else show(j,demo)}
 catch(e){$('out').innerHTML='<div class="card err">Server tidak merespons.</div>'}
 $('go').disabled=$('demo').disabled=false;$('go').textContent='Bandingkan'}
function col(t,c,x,d){return `<div class="card"><h2 class="${c}">${t}</h2><div class="k" style="margin-bottom:8px">${d}</div><div class="k">Perkiraan untung</div><div class="v ${c}">${f(x.profit)} SPD</div>
 <div class="k">Modal terpakai ${f(x.cost)} SPD (${f(x.util,1)}% dari modal)</div><div class="bar"><i style="width:${Math.min(100,x.util)}%;background:var(--${c=='g'?'gr':'dp'})"></i></div>
 <div class="k">${x.n} produk dipilih | waktu hitung ${f(x.ms,1)} ms</div>
 <div class="k" style="margin-top:6px">Sisa uang jika dijual (simulasi)</div><div><b>${f(x.surplus)} SPD</b> | stok terjual ${f(x.sell_through,1)}%</div></div>`}
function show(j,demo){let t='';
 const od=new Set(j.only_dp),og=new Set(j.only_greedy);
 j.packages.forEach(p=>{t+=`<tr class="${od.has(p.sku)?'od':og.has(p.sku)?'og':''}"><td>Produk ${p.sku}</td><td>${p.q}</td><td>${f(p.price)}</td><td>${f(p.cost)}</td><td>${f(p.profit)}</td><td>${f(p.ratio,3)}</td><td>${p.greedy?'&#10003;':''}</td><td>${p.dp?'&#10003;':''}</td></tr>`});
 let cs='';
 if(demo){const big=j.packages.filter(p=>od.has(p.sku)).sort((a,b)=>b.cost-a.cost)[0];
  cs=`<div class="card" style="margin-top:12px;border-color:var(--gr)"><h2>Kenapa kasus ini menarik?</h2>
  <ul style="margin:0;padding-left:18px;font-size:14px;line-height:1.6">
  <li>Greedy kalah ${f(j.gap,2)}%, selisih terbesar dari semua percobaan.</li>
  <li>Greedy hanya memakai ${f(j.greedy.util,1)}% modal.${big?` Produk ${big.sku} (biaya ${f(big.cost)} SPD) tidak muat lagi.`:''}</li>
  <li>DP melepas ${j.only_greedy.length} produk kecil agar produk besar masuk, modal terpakai ${f(j.dp.util,1)}%.</li>
  ${big&&big.sku==19?`<li>Tapi produk 19 diperkirakan laku ${big.q} unit, nyatanya hanya 35. Sisa uang DP jadi lebih kecil.</li>`:''}
  </ul></div>`}
 let ex;
 if(j.diff>0.004){ex=`DP lebih untung ${f(j.diff)} SPD (Greedy kalah ${f(j.gap,2)}%).`}
 else{ex='Perkiraan untung Greedy dan DP sama.'}
 const ds=j.dp.surplus-j.greedy.surplus;
 let hi=ds>0.004?`Sisa uang jika dijual: DP lebih besar ${f(ds)} SPD.`:ds<-0.004?`Sisa uang jika dijual: DP justru lebih kecil ${f(-ds)} SPD.`:'Sisa uang jika dijual sama.';
 $('out').innerHTML=`<div class="two">${col('Greedy','g',j.greedy,'Pilih yang paling untung per biaya dulu')}${col('Dynamic Programming (DP)','d',j.dp,'Cari kombinasi terbaik dari semua kemungkinan')}</div>
 <div class="card msg" style="margin-top:12px">${ex}<br>${hi}</div>${cs}
 <div class="card" style="margin-top:12px"><h2>Daftar produk</h2><p class="note">Hijau: hanya dipilih DP &middot; Oranye: hanya dipilih Greedy</p>
 <div class="tw"><table><tr><th>Produk</th><th>Jumlah (unit)</th><th>Harga jual/unit</th><th>Biaya beli</th><th>Untung</th><th>Untung per biaya</th><th>Greedy</th><th>DP</th></tr>${t}</table></div></div>`}
$('go').onclick=()=>run(false);$('demo').onclick=()=>{$('week').value=79;$('scen').value='S4_42';document.querySelector('[name=mode][value=persen]').checked=true;$('m1').style.display='';$('m2').style.display='none';$('pct').value=90;$('pctv').textContent=90;run(true)};
</script></body></html>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    print('Menyiapkan data ...', flush=True)
    prepare()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    url = f'http://localhost:{a.port}'
    print(f'Demo berjalan di {url}  (tekan Ctrl+C untuk berhenti)')
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nBerhenti.')


if __name__ == '__main__':
    main()
