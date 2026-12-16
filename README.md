# Source Code Final Project DAA
**Optimasi Pengadaan Persediaan Produk dengan Keterbatasan Modal Menggunakan Algoritma Greedy dan Dynamic Programming**

Satu perintah menjalankan perbandingan Greedy dan Dynamic Programming (DP) pada dataset `data/data_processed.csv`
(Tech-Gadget Retailer Weekly Sales) dan mencetak laporan yang mengikuti alur makalah.
Satuan harga **SPD** adalah satuan harga dataset (bukan rupiah). Biaya pengadaan adalah skenario simulasi; hasil bukan laba aktual.

## Anggota Kelompok (Kelompok 4 — UNS)
- Muhammad Rizky Damar Eka Putra
- Rafi Alfarisy Nagisa Putra
- Farrel Naufal Maghribi

## Data
Dataset tidak disertakan di repositori ini. Unduh dataset dari https://demandprediction.github.io/dataset.html lalu letakkan sebagai `data/data_processed.csv` sebelum menjalankan program.

## Cara menjalankan
Butuh Python 3.11-3.13.
```bash
pip install -r requirements.txt
python run_all.py --cepat    # sebagian (minggu 79 dan 91), sekitar 3 menit; cocok untuk demo
python run_all.py            # penuh: 810 pasangan keputusan + waktu/memori, sekitar 20-25 menit
python run_all.py --cek      # penuh, lalu membandingkan angka dengan makalah (verifikasi)
```
Tabel hasil disimpan di folder `hasil/` (`pasangan_keputusan.csv`, `waktu_memori.csv`).
Folder `data/derived/` dan `results/` dibuat otomatis pada run pertama.

## Demo web lokal
```bash
python app.py        # lalu buka http://localhost:8000 (browser terbuka otomatis; Ctrl+C untuk berhenti)
```
Pilih minggu keputusan, skenario biaya, dan modal (% total biaya atau SPD), lalu tekan **Bandingkan**. Halaman menampilkan paket yang dipilih
Greedy dan DP berdampingan, profit estimasi, optimality gap, waktu solve, dan surplus kas simulasi. Tombol *Kasus menarik* mengisi
minggu 79, skenario S4_42, modal 90% (gap Greedy 14,8215%). Memakai kode dan data yang sama dengan `run_all.py`; run pertama menyiapkan parameter beberapa detik.

## Isi laporan di terminal
| Bagian | Isi |
|---|---|
| A. Dataset dan pembagian periode | 44 SKU, 98 minggu; development minggu 1-78, testing minggu 79-98 |
| B. Formulasi 0/1 knapsack | fungsi tujuan, kendala modal, Greedy dan DP |
| C. Pengukuran dan metrik | profit estimasi, optimality gap, utilisasi modal, surplus kas simulasi, sell-through, waktu, memori |
| 1. Validitas model | MAE dan WAPE tiga metode estimasi (MA4 terpilih); pemeriksaan kelayakan solusi |
| 2. Kualitas solusi pada testing | Greedy vs DP: profit estimasi, utilisasi, optimality gap |
| 3. Sensitivitas periode dan biaya | gap per skenario biaya (S1-S5) dan per minggu |
| 4. Sensitivitas kapasitas modal | gap per tingkat modal relatif dan absolut |
| 5. Evaluasi historis | surplus kas simulasi, sell-through, perbandingan per pasangan |
| 6. Waktu eksekusi dan memori | 45 instance (minggu 79/89/98, skenario S1,S2,S3,S4_42,S5_42, modal 10/50/90%) |
| Kesimpulan perbandingan | ringkasan kualitas, kondisi Greedy meleset, biaya komputasi, evaluasi historis, keterbatasan, rekomendasi |

## Berkas
| Berkas | Fungsi |
|---|---|
| `run_all.py` | Program utama (laporan di atas) |
| `app.py` | Demo web lokal (satu keputusan, Greedy vs DP) |
| `data/data_processed.csv` | Satu-satunya dataset |
| `src/parameter_engineering.py` | Estimasi MA4, skenario biaya S1-S5, anggaran, pembentukan instance |
| `src/greedy.py`, `src/dp_dense.py` | Algoritma Greedy dan DP |
| `src/solver.py`, `src/solver_common.py`, `src/instances.py` | Pemanggil solver, pemeriksaan kendala, pembaca instance |
| `experiment_config.json` | Parameter eksperimen (pembagian minggu, skenario, seed, anggaran) |

## Catatan
- Angka bagian 1-5 pada mode penuh sama dengan makalah (diverifikasi dengan `--cek`). Mode `--cepat` hanya memakai 2 minggu, sehingga angkanya berbeda.
- **Waktu dan memori (bagian 6) diukur ulang di komputer yang menjalankan**, dalam satu proses, dan memori berupa puncak alokasi Python/NumPy.
  Karena itu angkanya berbeda dari makalah (yang memakai proses terpisah dan pemantauan RSS di Windows). Polanya sama:
  waktu dan memori DP naik seiring kapasitas modal, sedangkan Greedy hampir konstan.
- Dataset bersumber dari halaman pendamping buku *Demand Prediction in Retail* (https://demandprediction.github.io/dataset.html); cek lisensinya sebelum dipublikasikan ulang.
