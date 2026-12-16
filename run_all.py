"""Perbandingan Greedy dan Dynamic Programming (DP) pada pengadaan persediaan terbatas modal.

Satu perintah menghasilkan seluruh analisis sesuai alur makalah:
  data dan formulasi 0/1 knapsack -> pengukuran dan metrik -> validitas model -> kualitas solusi pada testing
  -> sensitivitas periode dan biaya -> sensitivitas kapasitas modal -> evaluasi historis
  -> waktu eksekusi dan memori -> kesimpulan perbandingan.

Pemakaian
  python run_all.py            penuh: 810 pasangan keputusan + pengukuran waktu (sekitar 15-20 menit)
  python run_all.py --cepat    sebagian (minggu 79 dan 91, 162 pasangan; sekitar 3 menit)
  python run_all.py --cek      penuh, lalu bandingkan angka dengan makalah (verifikasi)
Hasil tabel disimpan di folder hasil/.
"""
import argparse, math, statistics, sys, time, tracemalloc
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import parameter_engineering
from src.instances import load_instance
from src.solver import solve

WEEKS = [79, 81, 83, 85, 87, 89, 91, 93, 95, 98]
SCENARIOS = ['S1', 'S2', 'S3', 'S4_42', 'S4_123', 'S4_2026', 'S5_42', 'S5_123', 'S5_2026']
BUDGETS = [('relative', x) for x in (10, 30, 50, 70, 90, 100)] + [('absolute', x) for x in (25, 50, 75)]
REL = [10, 30, 50, 70, 90, 100]


# ------------------------------------------------------------------ format
def idn(x, d=2):
    """Angka berformat Indonesia: 1.234,56"""
    return f'{x:,.{d}f}'.replace(',', '#').replace('.', ',').replace('#', '.')


def table(headers, rows, left=1):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = lambda r: '  '.join(str(c).ljust(w[i]) if i < left else str(c).rjust(w[i]) for i, c in enumerate(r))
    out = [line(headers), '  '.join('-' * x for x in w)] + [line(r) for r in rows]
    return '\n'.join('  ' + s for s in out)


def head(t):
    print('\n' + '=' * 78 + f'\n{t}\n' + '=' * 78)


def grp(df, col, order=None):
    g = df.groupby(col)
    return [(k, g.get_group(k)) for k in (order or sorted(g.groups))]


# ------------------------------------------------------------------ data
def load_context():
    if not (ROOT / 'results/parameters/instance_capacity_memory.csv').exists():
        print('Menyiapkan parameter dari data/data_processed.csv (sekali saja) ...', flush=True)
        parameter_engineering.run(ROOT)
    opt = pd.read_csv(ROOT / 'data/derived/optimization_dataset.csv')
    opt = opt[opt.split == 'testing']
    demand = {(int(r.week_index), r.scenario_id, int(r.sku)): int(r.demand_estimate) for r in opt.itertuples()}
    act = pd.read_csv(ROOT / 'data/derived/testing_actuals.csv', dtype={'actual_weekly_price': str})
    actual = {(int(r.week_index), int(r.sku)): (int(r.actual_weekly_sales), Decimal(r.actual_weekly_price))
              for r in act.itertuples()}
    return demand, actual


def historical(selected, week, scenario, cost, demand, actual):
    """Surplus kas simulasi = pendapatan simulasi (dibulatkan half-up ke sen) - biaya pengadaan simulasi."""
    q = sold = 0
    revenue = Decimal(0)
    for sku in selected:
        n = demand[(week, scenario, sku)]
        sales, price = actual[(week, sku)]
        u = min(n, sales)
        q += n; sold += u; revenue += u * price
    rev = int((revenue * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    return dict(procured=q, sold=sold, unsold=q - sold, sell_through=100 * sold / q if q else float('nan'),
                surplus=(rev - cost) / 100)


def run_quality(weeks, demand, actual, limit_note):
    rows, t0 = [], time.time()
    ids = [(w, s, t, x) for w in weeks for s in SCENARIOS for t, x in BUDGETS]
    for n, (w, s, t, x) in enumerate(ids, 1):
        iid = f'W{w}_{s}_{t}_{x}'
        data, _ = load_instance(ROOT, iid, allow_testing=True)
        r = dict(instance_id=iid, week=w, scenario=s, budget_type=t, budget_level=x, budget=data['budget_integer'] / 100)
        for a, tag in (('greedy', 'g'), ('dp_dense', 'd')):
            out, _ = solve(data, a)
            assert out['status'] == 'SUCCESS', (iid, a)
            r[tag + '_profit'] = out['profit_integer'] / 100
            r[tag + '_cost'] = out['cost_integer'] / 100
            h = historical(out['selected_skus'], w, s, out['cost_integer'], demand, actual)
            r.update({f'{tag}_{k}': v for k, v in h.items()})
            r[tag + '_n'] = len(out['selected_skus'])
        rows.append(r)
        if n % 100 == 0 or n == len(ids):
            print(f'  ... {n}/{len(ids)} pasangan keputusan ({time.time() - t0:.0f} detik)', flush=True)
    df = pd.DataFrame(rows)
    df['gap'] = 100 * (df.d_profit - df.g_profit) / df.d_profit
    df['struct'] = df.scenario.map(lambda s: 'seragam' if s in ('S1', 'S2', 'S3') else 'heterogen')
    return df


def run_timing(weeks, scenarios, levels, repeats):
    out = []
    total, t_start = len(weeks) * len(scenarios) * len(levels), time.time()
    for w in weeks:
        for sc in scenarios:
            for x in levels:
                if out and len(out) % 5 == 0:
                    print(f'  ... pengukuran {len(out)}/{total} instance ({time.time() - t_start:.0f} detik)', flush=True)
                data, _ = load_instance(ROOT, f'W{w}_{sc}_relative_{x}', allow_testing=True)
                r = dict(week=w, scenario=sc, level=x)
                for a, tag in (('greedy', 'g'), ('dp_dense', 'd')):
                    ts = []
                    for _ in range(repeats):
                        t0 = time.perf_counter(); res, _ = solve(data, a); ts.append((time.perf_counter() - t0) * 1000)
                    tracemalloc.start(); tracemalloc.reset_peak(); solve(data, a)
                    r[tag + '_ms'] = statistics.median(ts)
                    r[tag + '_mib'] = tracemalloc.get_traced_memory()[1] / 2 ** 20
                    tracemalloc.stop()
                    if tag == 'd':
                        r['cap'] = res.get('capacity_reduced')
                out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ laporan
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cepat', action='store_true', help='jalankan sebagian (minggu 79 dan 91)')
    ap.add_argument('--cek', action='store_true', help='bandingkan angka dengan makalah (verifikasi)')
    a = ap.parse_args()
    weeks = [79, 91] if a.cepat else WEEKS
    t_start = time.time()

    demand, actual = load_context()
    fv = pd.read_csv(ROOT / 'results/parameters/forecast_validation.csv').set_index('method')
    raw = pd.read_csv(ROOT / 'data/data_processed.csv')

    print('PERBANDINGAN GREEDY DAN DYNAMIC PROGRAMMING PADA PENGADAAN PERSEDIAAN TERBATAS MODAL')
    print('Dataset: Tech-Gadget Retailer Weekly Sales. SPD = satuan harga dataset (bukan rupiah).')
    print('Biaya pengadaan adalah skenario simulasi; hasil bukan laba aktual.')
    if a.cepat:
        print('MODE CEPAT: hanya minggu testing 79 dan 91 (angka berbeda dari makalah, yang memakai 10 minggu).')

    head('A. DATASET DAN PEMBAGIAN PERIODE')
    print(table(['Karakteristik', 'Nilai'], [
        ['SKU', raw.sku.nunique()], ['Observasi', f'{len(raw):,}'.replace(',', '.')], ['Minggu', raw.week.nunique()],
        ['Development (estimasi dan pemilihan parameter)', 'minggu 1-78'],
        ['Testing (evaluasi algoritma)', 'minggu 79-98'],
        ['Minggu testing yang dievaluasi', ', '.join(map(str, weeks))],
    ]))

    head('B. FORMULASI 0/1 KNAPSACK')
    print('  Untuk tiap paket SKU i (rata-rata estimasi permintaan q_i x harga estimasi p_i):')
    print('    pendapatan estimasi r_i = q_i p_i,  biaya pengadaan simulasi c_i = a_i r_i,  profit estimasi v_i = r_i - c_i')
    print('  Keputusan x_i = 1 bila paket i dibeli, 0 bila tidak.')
    print('    maksimumkan   Z = sum_i v_i x_i')
    print('    dengan syarat sum_i c_i x_i <= B (modal),  x_i dalam {0,1}')
    print('  Greedy : urutkan paket menurut rasio v_i/c_i, ambil selama modal cukup (heuristik).')
    print('  DP     : tabel optimum F_j(b) = max{F_(j-1)(b), F_(j-1)(b - c_j) + v_j} (eksak untuk model ini).')

    head('C. PENGUKURAN DAN METRIK')
    print(table(['Metrik', 'Definisi'], [
        ['Profit estimasi', 'Z pada fungsi tujuan (estimasi permintaan, harga, dan biaya simulasi)'],
        ['Optimality gap (%)', '100 (Z_DP - Z_Greedy) / Z_DP'],
        ['Utilisasi modal (%)', '100 x biaya paket terpilih / B'],
        ['Surplus kas simulasi', 'pendapatan dari penjualan aktual (maks. sebesar kuantitas dibeli) dikurangi biaya pengadaan'],
        ['Sell-through (%)', '100 x unit terjual / unit dibeli (simulasi)'],
        ['Waktu (ms), memori (MiB)', 'median waktu solve; puncak alokasi memori Python/NumPy saat solve'],
    ], left=2))
    print(f'  Cakupan: {len(weeks)} minggu x {len(SCENARIOS)} skenario biaya x {len(BUDGETS)} modal = '
          f'{len(weeks) * len(SCENARIOS) * len(BUDGETS)} pasangan keputusan (Greedy dan DP pada instance yang sama).')

    print('\nMenjalankan Greedy dan DP ...', flush=True)
    df = run_quality(weeks, demand, actual, a.cepat)
    (ROOT / 'hasil').mkdir(exist_ok=True)
    N = len(df)

    # ---- 1 validitas model
    head('1. VALIDITAS MODEL')
    print('  Metode estimasi permintaan, diuji pada minggu development (3.080 observasi SKU-minggu):')
    names = {'historical_mean': 'Rerata historis', 'ma4': 'Moving average 4 minggu (MA4)', 'ma8': 'Moving average 8 minggu (MA8)'}
    print(table(['Metode', 'MAE (unit)', 'WAPE (%)'],
                [[names[m], idn(fv.loc[m, 'MAE'], 4), idn(fv.loc[m, 'WAPE_percent'], 4)] for m in names]))
    feas = bool(((df.g_cost <= df.budget + 1e-9) & (df.d_cost <= df.budget + 1e-9)).all())
    never_lower = bool((df.d_profit >= df.g_profit).all())
    print(f'  MA4 dipilih karena MAE terendah, tetapi WAPE masih {idn(fv.loc["ma4", "WAPE_percent"], 2)}%: estimasi permintaan cukup meleset.')
    print(f'  Pemeriksaan solusi: seluruh {N} solusi Greedy dan DP memenuhi kendala modal: {"ya" if feas else "TIDAK"}; '
          f'DP tidak pernah di bawah Greedy: {"ya" if never_lower else "TIDAK"}.')

    # ---- 2 kualitas solusi
    head('2. KUALITAS SOLUSI PADA TESTING')
    hi, eq, lo = int((df.d_profit > df.g_profit).sum()), int((df.d_profit == df.g_profit).sum()), int((df.d_profit < df.g_profit).sum())
    util = lambda c: (100 * df[c] / df.budget).mean()
    print(table(['Metrik', 'Greedy', 'DP'], [
        ['Rerata profit estimasi (SPD)', idn(df.g_profit.mean()), idn(df.d_profit.mean())],
        ['Median profit estimasi (SPD)', idn(df.g_profit.median()), idn(df.d_profit.median())],
        ['Rerata biaya pengadaan simulasi (SPD)', idn(df.g_cost.mean()), idn(df.d_cost.mean())],
        ['Utilisasi modal rerata (%)', idn(util('g_cost'), 4), idn(util('d_cost'), 4)],
        ['Solusi optimum (%)', idn(100 * eq / N), idn(100.0)],
    ]))
    diff = df.d_profit.mean() - df.g_profit.mean()
    print(f'\n  DP lebih tinggi pada {hi} pasangan ({idn(100 * hi / N)}%), sama pada {eq} ({idn(100 * eq / N)}%), lebih rendah pada {lo}.')
    print(f'  Selisih rerata profit estimasi DP - Greedy: {idn(diff)} SPD ({idn(100 * diff / df.g_profit.mean(), 4)}% dari rerata Greedy).')
    print(f'  Optimality gap Greedy: rerata {idn(df.gap.mean(), 4)}%, median {idn(df.gap.median(), 4)}%, '
          f'kuartil 3 {idn(df.gap.quantile(.75), 4)}%, maksimum {idn(df.gap.max(), 4)}%.')
    print(f'  Gap <= 1%: {int((df.gap <= 1).sum())} pasangan; > 10%: {int((df.gap > 10).sum())} pasangan.')
    nc = df[~((df.budget_type == 'relative') & (df.budget_level == 100))]
    print(f'  Tanpa kontrol modal 100% ({len(nc)} pasangan): Greedy optimum {idn(100 * (nc.gap == 0).mean())}%, gap rerata {idn(nc.gap.mean(), 4)}%.')

    # ---- 3 sensitivitas periode dan biaya
    head('3. SENSITIVITAS PERIODE DAN BIAYA')
    print('  a) Skenario biaya (gap Greedy terhadap DP):')
    rows = [[k, idn(g.gap.mean(), 4), idn(g.gap.median(), 4), idn(g.gap.max(), 4), idn(100 * (g.gap == 0).mean())]
            for k, g in grp(df, 'scenario', SCENARIOS)]
    print(table(['Skenario', 'Mean (%)', 'Median (%)', 'Maks (%)', 'Optimum (%)'], rows))
    sg = df.groupby('struct').gap.agg(['mean', 'max'])
    print(f'  Skenario seragam (S1-S3): gap rerata {idn(sg.loc["seragam", "mean"], 4)}%, maksimum {idn(sg.loc["seragam", "max"], 4)}%.')
    print(f'  Skenario heterogen (S4-S5): gap rerata {idn(sg.loc["heterogen", "mean"], 4)}%, maksimum {idn(sg.loc["heterogen", "max"], 4)}%.')
    print('\n  b) Minggu testing:')
    rows = [[f'Minggu {k}', idn(g.gap.mean(), 4), idn(g.gap.median(), 4), idn(g.gap.max(), 4)] for k, g in grp(df, 'week', weeks)]
    print(table(['Periode', 'Mean (%)', 'Median (%)', 'Maks (%)'], rows))

    # ---- 4 sensitivitas kapasitas modal
    head('4. SENSITIVITAS KAPASITAS MODAL')
    lv = [('relative', x, f'Relatif {x}%') for x in REL] + [('absolute', x, f'Absolut {x}%') for x in (25, 50, 75)]
    rows = []
    for t, x, lab in lv:
        g = df[(df.budget_type == t) & (df.budget_level == x)]
        rows.append([lab, idn(g.gap.mean(), 4), idn(g.gap.median(), 4), idn(g.gap.max(), 4)])
    print(table(['Modal', 'Mean (%)', 'Median (%)', 'Maks (%)'], rows))
    r90 = df[(df.budget_type == 'relative') & (df.budget_level == 90)].groupby('struct').gap.mean()
    print(f'  Pada modal relatif 90%: gap rerata skenario heterogen {idn(r90["heterogen"], 4)}% vs seragam {idn(r90["seragam"], 4)}%.')
    g100 = df[(df.budget_type == 'relative') & (df.budget_level == 100)]
    print(f'  Pada modal relatif 100% (modal = total biaya seluruh paket) gap rerata {idn(g100.gap.mean(), 4)}%, '
          'karena modal mencukupi seluruh paket.')

    # ---- 5 evaluasi historis
    head('5. EVALUASI HISTORIS (SURPLUS KAS SIMULASI)')
    print('  Penjualan aktual minggu testing dipakai sebagai proksi permintaan; biaya tetap biaya simulasi.')
    print(table(['Metrik', 'Greedy', 'DP'], [
        ['Rerata surplus kas simulasi (SPD)', idn(df.g_surplus.mean()), idn(df.d_surplus.mean())],
        ['Median surplus kas simulasi (SPD)', idn(df.g_surplus.median()), idn(df.d_surplus.median())],
        ['Sell-through rerata (%)', idn(df.g_sell_through.mean()), idn(df.d_sell_through.mean())],
        ['Rerata unit dibeli', idn(df.g_procured.mean()), idn(df.d_procured.mean())],
        ['Rerata unit tersisa', idn(df.g_unsold.mean()), idn(df.d_unsold.mean())],
        ['Pasangan dengan surplus negatif', int((df.g_surplus < 0).sum()), int((df.d_surplus < 0).sum())],
    ]))
    ds = df.d_surplus - df.g_surplus
    sh, se, sl = int((ds > 0).sum()), int((ds == 0).sum()), int((ds < 0).sum())
    print(f'\n  Surplus DP lebih tinggi pada {sh} pasangan ({idn(100 * sh / N)}%), sama pada {se} ({idn(100 * se / N)}%), '
          f'lebih rendah pada {sl} ({idn(100 * sl / N)}%).')
    print(f'  Selisih rerata surplus DP - Greedy: {idn(ds.mean())} SPD; median selisih {idn(ds.median())} SPD.')
    sp = df.gap.corr(ds, method='spearman')
    print(f'  Korelasi Spearman antara gap profit estimasi dan selisih surplus: {idn(sp, 4)}.')
    both = int(((df.d_profit > df.g_profit) & (ds < 0)).sum())
    print(f'  Dari {hi} pasangan dengan profit estimasi DP lebih tinggi, {both} justru memberi surplus DP lebih rendah.')
    print('  Ini bukan kontradiksi: optimasi memakai estimasi, evaluasi historis memakai penjualan aktual.')

    # ---- 6 waktu eksekusi dan memori
    head('6. WAKTU EKSEKUSI DAN MEMORI')
    tw = [79] if a.cepat else [79, 89, 98]
    ts_ = ['S1', 'S2', 'S3', 'S4_42', 'S5_42']
    tl = [10, 50, 90]
    rep = 3 if a.cepat else 5
    print(f'  Desain: minggu {", ".join(map(str, tw))} x skenario {", ".join(ts_)} x modal relatif {", ".join(f"{x}%" for x in tl)} '
          f'= {len(tw) * len(ts_) * len(tl)} instance; waktu = median {rep} pengulangan solve.')
    print('  Catatan: diukur dalam satu proses pada komputer ini; angka bergantung perangkat dan berbeda dari makalah.\n')
    print('  Pengukuran memerlukan beberapa menit (DP dijalankan berulang); progres ditampilkan di bawah.', flush=True)
    tm = run_timing(tw, ts_, tl, rep)
    tm['ratio'] = tm.d_ms / tm.g_ms
    rows = []
    for x in tl:
        g = tm[tm.level == x]
        rows.append([f'{x}%', idn(g.cap.median(), 0), idn(g.g_ms.median(), 3), idn(g.d_ms.median(), 3),
                     idn(g.ratio.median(), 1) + 'x', idn(g.g_mib.median(), 3), idn(g.d_mib.median(), 3)])
    print(table(['Modal', "Kapasitas B'", 'Greedy (ms)', 'DP (ms)', 'DP/Greedy', 'Mem Greedy (MiB)', 'Mem DP (MiB)'], rows))
    print(f'\n  Median seluruh instance: Greedy {idn(tm.g_ms.median(), 3)} ms, DP {idn(tm.d_ms.median(), 3)} ms; '
          f'median rasio DP/Greedy {idn(tm.ratio.median(), 1)}x.')
    print(f'  Puncak memori (median): Greedy {idn(tm.g_mib.median(), 3)} MiB, DP {idn(tm.d_mib.median(), 3)} MiB.')
    print("  Waktu dan memori DP naik seiring kapasitas B'; Greedy hampir konstan.")

    # ---- kesimpulan
    head('KESIMPULAN PERBANDINGAN')
    slower = tm.ratio.median()
    het, uni = sg.loc['heterogen', 'mean'], sg.loc['seragam', 'mean']
    worst = max(((g.gap.mean(), lab) for t, x, lab in lv for g in [df[(df.budget_type == t) & (df.budget_level == x)]]))
    print(f'  1. Kualitas: DP selalu optimal terhadap model (profit estimasi). Greedy sangat dekat: gap rerata '
          f'{idn(df.gap.mean(), 2)}% dan median {idn(df.gap.median(), 2)}%, sama dengan DP pada {idn(100 * eq / N, 1)}% pasangan.')
    print(f'  2. Kapan Greedy meleset: gap terbesar muncul pada skenario heterogen (rerata {idn(het, 2)}% vs {idn(uni, 2)}% pada seragam) '
          f'dan paling besar pada modal {worst[1]} (gap rerata {idn(worst[0], 2)}%); gap maksimum {idn(df.gap.max(), 2)}%.')
    print(f'  3. Biaya komputasi: DP sekitar {idn(slower, 0)}x lebih lambat (median rasio) dan memakai memori lebih besar yang tumbuh dengan kapasitas modal; Greedy hampir tidak terpengaruh.')
    print(f'  4. Evaluasi historis: rerata surplus kas simulasi DP lebih tinggi {idn(ds.mean())} SPD, tetapi pada {sl} pasangan '
          f'({idn(100 * sl / N, 1)}%) surplus DP lebih rendah. Optimum pada estimasi tidak menjamin hasil historis terbaik.')
    print(f'  5. Keterbatasan: biaya pengadaan adalah simulasi, dan WAPE estimasi MA4 {idn(fv.loc["ma4", "WAPE_percent"], 1)}%. '
          'DP optimal terhadap parameter model, bukan terhadap permintaan yang sebenarnya terjadi.')
    print(f'  Rekomendasi: bila keputusan perlu cepat dan selisih profit estimasi sebesar gap di atas dapat diterima, Greedy memadai;')
    print(f'  bila jaminan optimum terhadap model dibutuhkan, terutama pada skenario biaya heterogen dan {worst[1]}, DP lebih tepat')
    print('  dengan biaya waktu dan memori yang lebih besar.')

    for name, d in (('pasangan_keputusan', df), ('waktu_memori', tm)):
        d.to_csv(ROOT / 'hasil' / f'{name}.csv', index=False)
    print(f'\nSelesai dalam {time.time() - t_start:.0f} detik. Tabel lengkap: hasil/pasangan_keputusan.csv, hasil/waktu_memori.csv')

    if a.cek:
        paper = [('DP lebih tinggi', hi, 592), ('Sama', eq, 218), ('DP lebih rendah', lo, 0),
                 ('Rerata profit Greedy', round(df.g_profit.mean(), 2), 22399.98), ('Rerata profit DP', round(df.d_profit.mean(), 2), 22476.87),
                 ('Gap rerata', round(df.gap.mean(), 4), 0.4015), ('Gap median', round(df.gap.median(), 4), 0.0953),
                 ('Gap maksimum', round(df.gap.max(), 4), 14.8215),
                 ('Surplus Greedy rerata', round(df.g_surplus.mean(), 2), 6407.26), ('Surplus DP rerata', round(df.d_surplus.mean(), 2), 6957.54),
                 ('Surplus DP lebih tinggi', sh, 350), ('Surplus DP lebih rendah', sl, 242)]
        print('\nVERIFIKASI TERHADAP MAKALAH (--cek)')
        ok = True
        for k, v, p in paper:
            s = abs(v - p) < 1e-9; ok &= s
            print(f'  {k:28s} {v:>12}  makalah {p:>10}  {"OK" if s else "BEDA"}')
        return 0 if ok else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
