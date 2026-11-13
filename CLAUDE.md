# zeNitH-ML

Bagian dari Verifiable Crypto Portofolio Ledger.
Nama repo di GitHub: `zeNitH-ML` dan `zeNitH-BE`. Folder lokalnya masih
`portofolio-ml` dan `portofolio-be`, jadi path di bawah memakai nama folder.
Rencana lengkap: `../portofolio-be/spec/PROJECT_PLAN.md`.
Sebelum bekerja, baca bagian yang relevan: §0, §3.2, §5, §9, §10, §14 (Fase 0).

## Aturan git (wajib, tanpa pengecualian)
- Jangan pernah menjalankan git commit, git add, git push, git tag, git merge,
  git rebase, git cherry-pick, git revert, git reset, git pull, atau gh pr merge.
  Semua commit dibuat oleh saya.
- Yang boleh: git status, git diff, git log, git show.
- Saat saya meminta commit message: buat commit plan terpartisi sesuai
  PROJECT_PLAN.md §16.2, lalu berhenti. Jangan menjalankan perintah dari plan.

## Privasi (wajib, tanpa pengecualian)
- Informasi pribadi saya tidak boleh masuk ke repo ini dalam bentuk apa pun:
  total aset/kekayaan, saldo, modal disetor, nominal transaksi asli, dan
  agregat yang diturunkan darinya. Berlaku untuk kode, komentar, docstring,
  test, fixture, dokumen, notebook, dan commit message.
- Data asli (`portofolio.json`, backup, laporan, log, notebook) tinggal di
  `../crypto_analyzer/`, di luar semua repo. Jangan disalin ke sini.
- Contoh dan test memakai angka karangan. Fixture dari ledger asli harus
  disamarkan dulu (PROJECT_PLAN §3.1).
- Saat menyusun commit plan, tandai file atau baris yang memuat data pribadi.

## Repo ini
- Peran: oracle Python (pembukuan average cost lama, `crypto_analyzer`), kelak
  ml-worker dan lab riset.
- Bergantung pada (versi dipin): spec dari `zeNitH-BE` (belum ada tag).
- Build / test / lint: `uv sync`, `uv run pytest`
- Scope commit yang valid: `oracle`, `data`, `vol`, `var`, `regime`, `anomaly`,
  `cov`, `rag`, `worker`, `rlvr`, `exp`, `deps`
