# Catatan percobaan Music Remover

Diperbarui 29 Desember 2026, untuk extension versi 2.3.

## Ringkasan

Versi 2.3 memangkas delay suara mode Ringan dari sekitar 1,9 ke 1,2 detik, dan suaranya lebih natural daripada versi 2.2. Bayarannya, SDR turun: 0,4 dB untuk lagu di Ringan, serta 0,6 dB (lagu) dan 1,1 dB (bicara) di Seimbang. Di Ringan, sisa musik saat tidak ada vokal juga naik sekitar 3,5 dB.

Diukur pada 12 potongan lagu dan 12 campuran bicara dengan musik yang tidak dipakai untuk memilih setelan:

| Mode | Versi | SDR lagu (dB) | SDR bicara (dB) | Lubang lagu | Lubang bicara | Sisa musik tanpa vokal (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| Seimbang | 2.2 | 9,95 | 15,91 | 4,93 | 2,02 | -46,3 |
| Seimbang | 2.3 | 9,32 | 14,80 | 4,47 | 1,78 | -45,7 |
| Ringan | 2.2 | 7,21 | 11,56 | 5,86 | 2,54 | -29,8 |
| Ringan | 2.3 | 6,77 | 11,62 | 5,05 | 2,25 | -26,3 |

## Cara mengukur

Setiap percobaan memproses audio secara streaming seperti di extension, lalu dibandingkan dengan vokal aslinya.

- **SDR (dB)**: seberapa bersih vokalnya. Makin tinggi makin bagus.
- **Lubang**: seberapa banyak suara vokal yang ikut terhapus, penyebab suara terasa "diedit". Makin rendah makin natural.
- **Sisa musik tanpa vokal (dB)**: musik yang masih terdengar saat tidak ada vokal. Makin negatif makin sunyi.
- **Delay proses**: jarak dari suara masuk sampai boleh dihitung. Delay yang terdengar di Chrome lebih panjang, karena ditambah waktu hitung dan cadangan 0,15 detik.
- **Beban**: persen satu core CPU di mesin uji dengan onnxruntime biasa. Di browser lebih tinggi.

## 10 putaran: natural dan delay

Setelan dipilih memakai 14 potongan lagu MUSDB18 dan 14 campuran bicara dengan musik. Putaran 1 dibandingkan dengan Seimbang 2.2 (delay proses 1,4 detik; SDR 8,77 / 14,44; lubang lagu 6,34; beban 33%).

| No | Yang dicoba | Delay proses (detik) | SDR lagu / bicara (dB) | Lubang lagu | Beban | Keputusan |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Seimbang, jendela separuh | 0,65 | 8,32 / 14,30 | 6,46 | 38% | Dipakai: delay proses turun lebih dari separuh |
| 2 | Seimbang, konteks masa lalu lebih pendek | 0,70 | 8,29 / 13,87 | 6,42 | 34% | Dibuang: bicara lebih buruk |
| 3 | Ganti MDX 9482 dengan MDX 9703 | 0,65 | 8,67 / 14,52 | 5,58 | 37% | Dipakai: lubang berkurang 14% |
| 4 | Rata-rata 9482 dan 9703 | 0,65 | 8,66 / 14,54 | 5,96 | 76% | Dibuang: beban dua kali, hasil tidak lebih baik |
| 5 | Ringan, delay dipendekkan | 0,65 | 5,25 / 11,63 | 6,59 | 7% | Dipakai: kualitas sama dengan 1,4 detik |
| 6 | Ringan, kanal kiri dan kanan disatukan | 0,65 | 5,25 / 11,63 | 6,59 | 7% | Dibuang: modelnya sudah memberi hasil hampir sama di kedua kanal |
| 7 | Ringan, pelembutan dua kali lebih kuat | 0,65 | 5,03 / 11,60 | 6,02 | 7% | Dipakai: lubang berkurang 9% |
| 8 | Seimbang 9703, sambungan antarpotongan lebih pendek | 0,65 | 8,66 / 14,52 | 5,59 | 38% | Dibuang: tidak ada bedanya |
| 9 | Seimbang 9703, delay lebih pendek lagi | 0,53 | 8,64 / 14,44 | 5,52 | 48% | Dibuang: hanya hemat 0,12 detik, beban naik 28% |
| 10 | Seimbang 9703, pelembutan dua kali lebih kuat | 0,65 | 8,52 / 14,50 | 5,29 | 38% | Dibuang: sisa musik naik 3 dB di potongan pengecekan |

Di putaran 10, pelembutan juga dicoba dimatikan. Lubangnya naik ke 5,92, jadi pelembutan versi 2.2 dipertahankan.

Putaran 8 sempat memberi angka rusak karena alat ukurnya salah menghitung pergeseran waktu. Angka di tabel berasal dari tes ulang setelah dibetulkan.

## Hasil di Chrome

| Yang diukur | Hasil |
| --- | --- |
| Delay suara, Ringan | 1,19 detik (versi 2.2: 1,86) |
| Selisih suara dan gambar, Ringan | 24 milidetik |
| Delay suara, Langsung | 0,19 detik |
| Beban CPU, Ringan | 23% satu core (versi 2.2: sekitar 16%) |
| Beban CPU, Seimbang tanpa GPU | 159% satu core, jadi mode ini perlu GPU |
| Hasil WebGPU dibanding CPU, Seimbang | sama (selisih 0,00006%, diuji dengan GPU simulasi) |

## Percobaan sebelumnya, versi 2.0 sampai 2.2

| Mode | SDR lagu (dB) | SDR bicara (dB) | Beban di browser (satu core) | Delay suara (detik) |
| --- | --- | --- | --- | --- |
| Versi 1.0: Kim Vocal 2 | 6,0 | 16,8 | sekitar 490% | lebih dari 5,5 |
| 2.2 Langsung: DPDFNet-2 | 4,6 | 14,4 | sekitar 20% | sekitar 0,2 |

- **Dipakai: pelembutan saat ada vokal.** Lubang Ringan di lagu turun dari 7,67 ke 5,86, SDR turun 0,24 dB.
- **Dipakai: tumpang tindih jendela dikurangi.** Kerja Seimbang turun sekitar sepertiga dengan kualitas hampir sama.
- **Dipakai: gambar video ditunda** supaya pas dengan suara.
- **Dibuang: DPDFNet-8.** Beban 46% dibanding 17%, bicara hanya naik sekitar 0,5 dB.
- **Dibuang: mencampur Spleeter dengan MDX.** Hasilnya lebih buruk.

## Yang belum terbukti

- Beban dan delay Seimbang di GPU laptop asli belum pernah diukur.
- Kenaturalan dinilai dari angka lubang, belum dari tes dengar oleh orang.
- Delay 0,1 detik belum tercapai. Yang terdekat mode Langsung, dan itu khusus bicara.
