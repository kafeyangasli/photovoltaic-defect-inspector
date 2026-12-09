# Sampel uji Photovoltaic Defect Inspector

Folder ini berisi 15 pasangan citra elektroluminesensi (EL) dan mask referensi PNG berukuran 640 × 590 piksel. Sampel dipilih dari folder `tests` lokal untuk mencakup lima contoh per rentang luas cacat, termasuk mask dengan satu atau beberapa wilayah terhubung.

## Cara mencoba

1. Jalankan aplikasi dan buka **Defect inspection**.
2. Pilih salah satu berkas di **Try a bundled sample** untuk memuat citra dan mask sekaligus.
3. Untuk menguji alur unggah, unduh salah satu pasangan berikut. Unggah citra ke **EL image** dan mask dengan nama yang sama ke **Reference mask**. Unggah citra saja jika ingin melihat prediksi tanpa metrik terhadap mask.

| Citra EL | Mask | Rentang | Piksel cacat |
| --- | --- | --- | ---: |
| [Second_103_20210707094753_2.png](images/Second_103_20210707094753_2.png) | [Mask](labels/Second_103_20210707094753_2.png) | Kecil | 28 |
| [First__20210511202316_5.png](images/First__20210511202316_5.png) | [Mask](labels/First__20210511202316_5.png) | Kecil | 39 |
| [Third__20210509091040_1.png](images/Third__20210509091040_1.png) | [Mask](labels/Third__20210509091040_1.png) | Kecil | 61 |
| [Fourth__20210510052940_3.png](images/Fourth__20210510052940_3.png) | [Mask](labels/Fourth__20210510052940_3.png) | Kecil | 98 |
| [First_102_20210705190218_1.png](images/First_102_20210705190218_1.png) | [Mask](labels/First_102_20210705190218_1.png) | Kecil | 112 |
| [Second_102_20210707012833_1.png](images/Second_102_20210707012833_1.png) | [Mask](labels/Second_102_20210707012833_1.png) | Sedang | 123 |
| [Third__20210508220505_1.png](images/Third__20210508220505_1.png) | [Mask](labels/Third__20210508220505_1.png) | Sedang | 140 |
| [First__20210512001751_1.png](images/First__20210512001751_1.png) | [Mask](labels/First__20210512001751_1.png) | Sedang | 157 |
| [Fourth__20210509225101_5.png](images/Fourth__20210509225101_5.png) | [Mask](labels/Fourth__20210509225101_5.png) | Sedang | 184 |
| [Second__20210510082406_4.png](images/Second__20210510082406_4.png) | [Mask](labels/Second__20210510082406_4.png) | Sedang | 208 |
| [Third__20210508222201_1.png](images/Third__20210508222201_1.png) | [Mask](labels/Third__20210508222201_1.png) | Besar | 235 |
| [Fourth__20210509231936_5.png](images/Fourth__20210509231936_5.png) | [Mask](labels/Fourth__20210509231936_5.png) | Besar | 288 |
| [Second__20210511144535_1.png](images/Second__20210511144535_1.png) | [Mask](labels/Second__20210511144535_1.png) | Besar | 296 |
| [First_102_20210706072512_6.png](images/First_102_20210706072512_6.png) | [Mask](labels/First_102_20210706072512_6.png) | Besar | 369 |
| [Third__20210509092302_6.png](images/Third__20210509092302_6.png) | [Mask](labels/Third__20210509092302_6.png) | Besar | 506 |

Rentang untuk pemilihan sampel ini adalah kecil di bawah 120 piksel, sedang 120–214 piksel, dan besar mulai 215 piksel. Mask menggunakan nilai 0 untuk latar dan 255 untuk cacat.

## Atribusi dan lisensi

Citra dan mask berasal dari *MSPS: Monocrystalline Silicon Photovoltaic Cell Defect Segmentation Dataset* oleh Shenshen Zhao, Yumeng Hao, Chuhan Wang, dan Qidong Li (2026), © 2026 para penulis. Semua PNG disalin dengan isi dan nama berkas aslinya. Sertakan atribusi ini ketika mendistribusikan ulang sampel. [Dataset MSPS di Zenodo](https://doi.org/10.5281/zenodo.21549573) · [Lisensi CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
