# Photovoltaic Defect Inspector

Aplikasi segmentasi mikrodefek sel fotovoltaik berbasis citra elektroluminesensi menggunakan **Physics-Informed Multi-Scale Refinement Network (PMRNet)** dan **U-Net**.

| Identitas | |
|---|---|
| Nama | Maulana Ghazzam Adil Al Faiq |
| NIM | 24060124130083 |

> Disusun sebagai pemenuhan tugas mata kuliah **Visi Komputer [MIK1624722]**

## Deskripsi Proyek

Photovoltaic Defect Inspector merupakan aplikasi berbasis Streamlit yang dikembangkan untuk mendeteksi dan melakukan segmentasi mikrodefek pada sel fotovoltaik menggunakan citra elektroluminesensi (*Electroluminescence Imaging*).

Proyek ini bertujuan untuk mengevaluasi kemampuan generalisasi lintas domain (*cross-domain generalization*) dari arsitektur PMRNet yang awalnya dikembangkan untuk segmentasi citra medis, kemudian diterapkan pada permasalahan inspeksi sel fotovoltaik di bidang industri.

Sebagai pembanding, digunakan arsitektur U-Net dengan konfigurasi pelatihan dan metode evaluasi yang sama. Kedua model dilatih menggunakan dataset Monocrystalline Silicon Photovoltaic Cell Defect Segmentation (MSPS).

## Poin Utama

- Evaluasi generalisasi lintas domain PMRNet dari segmentasi citra medis ke inspeksi sel fotovoltaik.
- Pengujian menggunakan 503 citra elektroluminesensi dari dataset MSPS.
- PMRNet mencapai Dice Score sebesar **84,20%**, dengan selisih hanya **0,34 percentage points** terhadap U-Net.
- Pengurangan jumlah parameter sebesar **88,83%** dibandingkan U-Net.

## Hasil Eksperimen

Pelatihan dan evaluasi U-Net serta PMRNet dilakukan di [notebook Kaggle](https://www.kaggle.com/code/kafeyangasli/pmrnet-msps-crossdomain-segmentation). 

Tabel dan grafik berikut merangkum hasil evaluasi kedua model pada set uji MSPS.

| Metrik | U-Net | PMRNet |
|---|---:|---:|
| Dice Score | 84,54% | 84,20% |
| Intersection over Union | 73,22% | 72,72% |
| Precision | 84,93% | 84,42% |
| Recall | 84,15% | 83,99% |
| Boundary F1-Score | 94,84% | 94,77% |
| Average Precision | 91,09% | 90,48% |
| Jumlah Parameter | 7.762.465 | 867.271 |
| Inference Latency | 23,03 ms | 29,97 ms |

![Grafik perbandingan metrik segmentasi U-Net dan PMRNet pada set uji](results/figures/overall_metrics.png)

Terlihat bahwa PMRNet mampu menghasilkan performa segmentasi yang kompetitif terhadap U-Net dengan jumlah parameter 88,83% lebih sedikit. 

Meskipun demikian, PMRNet memiliki inference latency yang lebih tinggi dibandingkan U-Net, sehingga merupakan sebuah tradeoff dari jumlah parameter yang lebih rendah.

Hasil menunjukkan adanya potensi penerapan PMRNet pada domain di luar segmentasi citra medis, salahsatunya pada dalam inspeksi mikrodefek sel fotovoltaik.

## Instalasi dan Penggunaan

### 1. Persiapan Lingkungan

Pastikan Python 3.11 atau 3.12 dan Git telah terpasang. Penggunaan virtual environment disarankan untuk menghindari konflik antar-dependency.

### 2. Instalasi Dependency

(Opsional) Gunakan `venv` pada Windows PowerShell:

```bash
python -m venv .venv
.venv/Scripts/Activate.ps1
```

> **Note**: Perintah antar-OS mungkin berbeda.

Lalu jalankan perintah berikut:

```bash
pip install -r requirements.txt
```

Apabila menggunakan GPU, instal versi PyTorch dengan dukungan CUDA yang sesuai dengan perangkat.

### 3. Menyiapkan Arsitektur PMRNet

Dari direktori utama proyek, unduh implementasi PMRNet dan gunakan revisi yang cocok dengan checkpoint `models/PMRNet.pt`:

```bash
git clone https://github.com/KangBoce/PMRNet.git PMRNet
git -C PMRNet checkout --detach 5be809cd0df183ff4f139119b2aedc6742815aeb
```

Langkah ini menghasilkan berkas `PMRNet/PMRNet.py`. U-Net bisa dijalankan tanpa langkah ini.

### 4. Menjalankan Aplikasi

Jalankan perintah berikut pada direktori utama proyek:

```bash
python -m streamlit run app.py
```

Aplikasi dapat diakses melalui browser setelah Streamlit berhasil dijalankan.

Untuk mencoba tanpa mengunduh dataset lengkap, pilih **Try a bundled sample** di tab **Defect inspection**. Tersedia 15 pasangan citra EL dan mask yang juga bisa diunggah secara manual. [Daftar sampel, panduan, dan atribusi dataset](samples/README.md)

## Konfigurasi Inference

Aplikasi menggunakan tahapan preprocessing dan postprocessing sebagai berikut:

1. Konversi citra menjadi grayscale.
2. Resize citra menjadi 320 × 320 piksel menggunakan interpolasi bilinear.
3. Normalisasi intensitas piksel dengan membagi nilainya dengan 255.
4. Inference menggunakan model yang telah dilatih.
5. Konversi logits menjadi probabilitas menggunakan fungsi sigmoid.
6. Interpolasi probability map ke resolusi citra asli.
7. Pembentukan binary mask menggunakan threshold hasil kalibrasi pada validation set.

Ground truth tidak diperlukan untuk melakukan prediksi. Namun, pengguna dapat mengunggah ground truth untuk mengevaluasi hasil segmentasi secara kuantitatif.

Ground truth harus memiliki dimensi yang sama dengan citra asli dan menggunakan nilai nol sebagai background. Penggunaan format PNG disarankan untuk menghindari perubahan nilai piksel akibat kompresi lossy.

Jika ukuran ground truth berbeda atau mask gagal dibaca, prediksi tetap ditampilkan. Metrik dihitung setelah mask yang valid diunggah.

Waktu yang tampil saat inspeksi mengukur satu forward pass dengan model yang sudah dimuat. Tab **Experiment Results** memuat benchmark tersimpan dari eksperimen.

## Referensi

- **PMRNet:** [Physics-Informed Multi-Scale Refinement Network for Medical Image Segmentation](https://github.com/KangBoce/PMRNet), CVPR 2026.
- **Repository PMRNet:** [KangBoce/PMRNet](https://github.com/KangBoce/PMRNet).
- **Dataset MSPS:** [Monocrystalline Silicon Photovoltaic Cell Defect Segmentation](https://github.com/wch313/MSPS-Dataset).
- **U-Net:** [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), MICCAI 2015.
