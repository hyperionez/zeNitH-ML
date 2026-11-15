# zeNitH-ML

Sisi Python dari **zeNitH**, ledger portofolio crypto yang riwayatnya bisa dibuktikan tidak pernah diubah. Gambaran app lengkap, aturan pembukuan, dan aturan hashing ada di README `zeNitH-BE`.

## Peran repo ini

1. **Oracle (implementasi acuan).** `crypto_analyzer/oracle/` berisi versi Python dari aturan pembukuan (`ledger.py`, fungsi murni `replay(events) -> State` dengan `Decimal`) dan hashing v1 (`hashing.py`). Backend Rust di `zeNitH-BE` harus menghasilkan angka dan byte yang sama persis dengan oracle ini.
2. **Generator kontrak data.** Oracle menghasilkan file yang dipakai semua implementasi:
   - `fixtures.py`: kasus replay (riwayat sah beserta hasil yang diharapkan, dan riwayat yang wajib ditolak).
   - `vectors.py`: test vector hashing (payload, leaf, chain, root Merkle, bukti).
3. **ml-worker (nanti).** Layanan Python di Docker yang menjalankan model risiko terjadwal (volatilitas, VaR terkalibrasi, regime, anomali) dan endpoint embedding untuk pencarian catatan. Hasilnya ditulis ke Postgres; aplikasi Rust hanya membacanya.
4. **Lab riset.** Eksperimen yang protokolnya di-anchor lebih dulu, dan riset RLVR dengan ledger deterministik sebagai verifier.

## Menjalankan

```
uv sync
uv run pytest
```

Membuat ulang kontrak data ke repo `zeNitH-BE` yang ada di sebelah repo ini:

```
uv run python -m crypto_analyzer.oracle.fixtures ../zeNitH-BE/spec/fixtures/ledger-v2.json 2
uv run python -m crypto_analyzer.oracle.vectors ../zeNitH-BE/spec/test-vectors/stream0-v1.json
```

Semua angka di fixture dan test vector adalah angka karangan yang dibuat dari seed tetap, sehingga file bisa dibuat ulang persis sama.

## Data

Repo ini tidak menyimpan data portofolio asli dalam bentuk apa pun. Data asli tinggal di luar repo; `.gitignore` menolak file portofolio, backup, laporan, log, dan notebook sebagai pagar kedua.

## Lisensi

MIT
