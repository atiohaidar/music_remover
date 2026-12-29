# Catatan percobaan Music Remover

Diperbarui 29 Desember 2026, untuk extension versi 2.4.

## Ringkasan

Versi 2.3.1 memperbaiki musik yang ikut masuk di versi 2.3. Penyebab utamanya "pengisi lubang": sedikit suara asli dicampurkan supaya vokal terdengar natural, dan musiknya ikut kembali. Di mode Ringan pengisi itu sekarang dimatikan. Bayarannya, vokal Ringan lebih berlubang daripada versi 2.3.

Diukur pada 12 potongan lagu dan 12 campuran bicara dengan musik:

| Mode | Versi | SDR lagu / bicara (dB) | Musik menempel saat vokal, lagu / bicara (dB) | Sisa musik tanpa vokal (dB) | Lubang lagu / bicara |
| --- | --- | --- | --- | --- | --- |
| Seimbang | 2.3 | 9,32 / 14,80 | -20,8 / -17,3 | -45,7 | 4,47 / 1,78 |
| Seimbang | 2.3.1 | 9,29 / 14,77 | -20,9 / -17,3 | -50,5 | 5,01 / 1,86 |
| Ringan | 2.3 | 6,77 / 11,62 | -16,5 / -13,3 | -26,3 | 5,05 / 2,25 |
| Ringan | 2.3.1 | 7,24 / 11,52 | -19,7 / -15,1 | -34,2 | 6,85 / 2,81 |

Seimbang lebih bersih dan lebih natural daripada Ringan sekaligus, jadi mode Otomatis sekarang berusaha lebih keras memakai Seimbang.

## Cara mengukur

Setiap percobaan memproses audio secara streaming seperti di extension, lalu dibandingkan dengan vokal aslinya.

- **SDR (dB)**: seberapa bersih vokalnya. Makin tinggi makin bagus.
- **Lubang**: seberapa banyak suara vokal yang ikut terhapus, penyebab suara terasa "diedit". Makin rendah makin natural.
- **Sisa musik tanpa vokal (dB)**: musik yang masih terdengar saat tidak ada vokal. Makin negatif makin sunyi.
- **Musik menempel saat vokal (dB)**: musik yang lolos di nada-nada yang seharusnya cuma berisi musik, selagi vokal bunyi. Makin negatif makin bersih.
- **Musik murni**: lagu tanpa vokal sama sekali dimasukkan, dan idealnya hasilnya hening. Tes ini baru ada sejak putaran 11, karena cuma 3 dari 50 potongan lagu yang punya bagian tanpa vokal.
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

## Putaran 11 sampai 20: musik yang ikut masuk

Diuji di 12 potongan lagu dan 12 campuran bicara lain. Pembanding Ringan 2.3: SDR lagu 6,91; musik menempel -15,9 dB; lubang lagu 4,39; musik murni -29,6 dB (lagu). Pembanding Seimbang 2.3: 9,01; -20,7 dB; 3,60; -29,7 dB.

| No | Yang dicoba | SDR lagu (dB) | Musik menempel, lagu (dB) | Lubang lagu | Musik murni, lagu / bicara (dB) | Keputusan |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | Ringan, gerbang suara longgar | 6,89 | -15,9 | 4,57 | -30,5 / -34,7 | Dibuang: kalah dari putaran 12 |
| 12 | Ringan, gerbang suara sedang | 6,87 | -16,0 | 4,88 | -31,0 / -38,4 | Dipakai: bocor turun, vokal hampir sama |
| 13 | Ringan, gerbang suara ketat | 6,79 | -16,3 | 5,43 | -31,4 / -40,8 | Dibuang: vokal mulai terpotong |
| 14 | Ringan, melihat lebih jauh ke depan | 6,92 | -16,0 | 4,49 | -31,7 / -31,7 | Dibuang: menambah delay atau beban, bagian bicara tidak membaik |
| 15 | Ringan, delay kembali ke 1,4 detik | 6,92 | -16,1 | 4,40 | -28,0 / -30,2 | Dibuang: bocor tidak berkurang |
| 16 | Ringan, tanpa pelembutan dan pengisi | 7,01 | -19,7 | 6,94 | tidak diukur | Dibuang: lubang paling banyak |
| 17 | Ringan, pengisi dimatikan, pelembutan tetap | 7,06 | -18,7 | 5,96 | tidak diukur | Dipakai: SDR tertinggi, musik menempel turun 2,8 dB |
| 18 | Ringan, pelembutan hanya di nada yang yakin vokal | 7,03 | -19,1 | 6,41 | tidak diukur | Dibuang: lubang bertambah, untung kecil |
| 19 | Sama dengan 18, lebih selektif | 7,02 | -19,6 | 6,81 | tidak diukur | Dibuang: hampir sama dengan 16 |
| 20 | Seimbang, gerbang suara sedang | 8,98 | -20,8 | 3,90 | tidak diukur | Dipakai: di set lain musik murni turun dari -28,7 ke -31,2 dB |

Putaran 16 sampai 19 memakai gerbang putaran 12 dan melihat lebih jauh ke depan. Mematikan pengisi di Seimbang juga dicoba: untungnya cuma 0,5 dB, sedangkan lubangnya naik dari 4,64 ke 5,47, jadi pengisi kecilnya dipertahankan.

**Mode Otomatis.** Kalau GPU terlalu lambat untuk Seimbang dengan delay 0,65 detik, Otomatis sekarang mencoba Seimbang dengan delay 1,4 detik dulu sebelum pindah ke Ringan. Logikanya diuji dengan GPU tiruan, belum di GPU laptop asli.

**Fine-tuning belum dilakukan.** Mesin uji cuma punya CPU 4 core, dan MUSDB18 yang dipakai untuk mengukur hanya boleh untuk keperluan pendidikan nonkomersial. Butuh GPU dan data latih yang lisensinya cocok.

## Versi 2.4: mode Jernih

Kim Vocal 2 dibuat menerima jendela pendek, lalu diberi gerbang suara yang sama dengan Seimbang. Hasilnya lebih bersih daripada Seimbang, dengan beban hampir tiga kali lipat (109% dibanding 38% satu core).

| Set tes (12 lagu + 12 bicara) | Mode | SDR lagu / bicara (dB) | Musik menempel, lagu / bicara (dB) | Lubang lagu / bicara |
| --- | --- | --- | --- | --- |
| A | Seimbang | 9,29 / 14,77 | -20,9 / -17,3 | 5,01 / 1,86 |
| A | Jernih | 10,45 / 15,78 | -21,7 / -18,3 | 4,43 / 1,76 |
| B | Seimbang | 7,93 / 16,98 | -19,8 / -17,1 | 5,19 / 1,86 |
| B | Jernih | 9,08 / 18,69 | -21,3 / -18,5 | 4,62 / 1,80 |

- **Bocor di musik murni: hasilnya campur.** Set A: Jernih -24,2 / -23,3 dB (lagu / bicara), Seimbang -29,4 / -28,3 dB, dan bocor terdengar 6% waktu dibanding 2 sampai 3%. Set B: Jernih -35,2 / -34,7 dB, Seimbang -31,2 / -34,2 dB.
- **Delay.** Dipilih 1,4 detik, karena di 0,65 detik SDR lagu turun 0,4 dB dan bebannya naik.
- **Tidak dipakai Otomatis**, karena di set A bocornya lebih sering. Jernih hanya jalan kalau dipilih sendiri.

## Hasil di Chrome, versi 2.3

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
