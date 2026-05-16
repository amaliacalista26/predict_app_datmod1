# Prediksi Kerugian Ekonomi Bencana Alam

Aplikasi Streamlit untuk memprediksi kerugian ekonomi berdasarkan karakteristik bencana alam.

## Cara Deploy ke Streamlit Cloud

1. Buat repo baru di GitHub
2. Upload semua file ini ke repo (termasuk `PureDataset1970_2021.csv`)
3. Buka [share.streamlit.io](https://share.streamlit.io)
4. Login → New app → pilih repo
5. Set **Main file path**: `app.py`
6. Klik Deploy

## File yang Dibutuhkan

- `app.py` — aplikasi utama
- `requirements.txt` — dependensi Python
- `PureDataset1970_2021.csv` — dataset (upload ke root repo)

## Input yang Dibutuhkan

- Jenis bencana
- Total korban jiwa
- Jumlah luka-luka
- Jumlah terdampak
- Jumlah kehilangan tempat tinggal
- Magnitudo bencana
- Tahun mulai dan selesai

## Output

- Estimasi kerugian ekonomi dalam 000 US$
- Kategori kerugian: Low / Medium / High
