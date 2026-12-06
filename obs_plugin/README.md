# OBS Studio Native Plugin: `obs-music-remover`

Native C++ audio & auto-sync filter plugin untuk **OBS Studio (Windows x64)** berbasis **ONNX Runtime (DirectML GPU + CPU)**.

Plugin ini mendaftarkan **3 filter terintegrasi** dalam satu file `.dll` (`obs-music-remover.dll`):

1. **`Music Remover (Audio)`**
   - Memisahkan vokal/suara dari background music secara real-time di dalam OBS menggunakan model ONNX yang sama dengan versi Web/Extension:
     - **GTCRN** (`gtcrn_simple.onnx`, 16 kHz Mono) — ultra-low latency (~50 ms), cocok untuk mic/live cepat.
     - **Kim Vocal 2 FP16 / FP32** (`Kim_Vocal_2_fp16.onnx`, 44.1 kHz Stereo) — pemisahan musik kuat berbasis MDX-Net dengan *sliding window* & *raised-cosine crossfade*.
     - **UVR-MDX-NET Voc_FT** (`UVR-MDX-NET-Voc_FT.onnx`, 44.1 kHz Stereo).
   - Mendukung **Target Deterministic Delay (ms)** sehingga latency terkunci stabil (tidak naik-turun), serta **Filter Strength (0–100%)** yang sudah *phase-aligned* dengan jalur dry.
   - Secara otomatis menyiarkan nilai delay aktif ke **Sync Group ID** internal.

2. **`Music Remover Auto-Sync (Video)`**
   - Pasang di **Scene**, **Display Capture**, **Window Capture**, atau **Webcam**.
   - Secara otomatis membaca delay dari `Music Remover (Audio)` dengan **Sync Group ID** yang sama (hingga `8000 ms`, melampaui batas 500 ms *Render Delay* bawaan OBS) menggunakan GPU texture ring buffer.
   - Hasilnya: video dan audio tanpa musik keluar **100% sinkron (lip-synced)** di stream maupun rekaman!

3. **`Music Remover Auto-Sync (Audio / Mic)`**
   - Pasang di **Microphone** atau sumber audio lain yang tidak perlu dihapus musiknya.
   - Otomatis menunda audio mic mengikuti **Sync Group ID** agar suara streamer, video, dan audio desktop tetap sinkron sempurna.

---

## Cara Build

### Opsi A: Otomatis lewat GitHub Actions (Tanpa Install Visual Studio)
File workflow sudah disiapkan di [`.github/workflows/build-obs-plugin.yml`](../.github/workflows/build-obs-plugin.yml).
1. Push folder `obs_plugin/` ke GitHub.
2. Buka tab **Actions** → pilih **Build OBS Music Remover Plugin (Windows x64)** → klik **Run workflow**.
3. Setelah selesai, download artifact **`obs-music-remover-windows-x64.zip`**.

### Opsi B: Build Lokal di Windows (Visual Studio 2022)
1. Install **Visual Studio 2022 Build Tools** (workload *Desktop development with C++*).
2. Download **OBS Studio Windows x64 SDK** (berisi `libobsConfig.cmake`, `obs.lib`, dan header `libobs`).
3. Buka **x64 Native Tools Command Prompt for VS 2022**, lalu jalankan:
   ```bat
   cd obs_plugin
   set OBS_SDK_DIR=C:\path\to\obs-sdk
   build.bat
   ```
   CMake akan otomatis mengunduh **ONNX Runtime DirectML** dan menyusun bundle siap pakai di `obs_plugin/build/dist/obs-music-remover/`.

---

## Cara Install di OBS Studio (Windows)

1. Ekstrak folder `obs-music-remover` ke direktori plugin global OBS:
   ```text
   C:\ProgramData\obs-studio\plugins\obs-music-remover\
   ├── bin\
   │   └── 64bit\
   │       ├── obs-music-remover.dll
   │       ├── onnxruntime.dll
   │       └── DirectML.dll
   └── data\
       └── models\
           ├── gtcrn_simple.onnx
           └── Kim_Vocal_2_fp16.onnx
   ```
   *(Catatan: Jika ingin memakai model tambahan seperti `Kim_Vocal_2.onnx` atau `UVR-MDX-NET-Voc_FT.onnx`, cukup taruh file `.onnx`-nya di folder `data\models\` atau arahkan lewat opsi **Folder Model ONNX** di properti filter.)*
2. Restart **OBS Studio**.

---

## Cara Setup Biar Audio & Video 100% Sinkron

1. **Pada Audio Source yang ada musiknya** (misal *Desktop Audio* / *Application Audio Capture*):
   - Klik kanan → **Filters** → `+` → pilih **`Music Remover (Audio)`**.
   - Pilih model (misal `Kim Vocal 2 FP16`), atur **MDX-Net Chunk Window** (misal `2500 ms`), dan pastikan **Sync Group ID** = `default`.
   - Lihat info di bagian bawah properti untuk mengetahui exact delay aktif (misal `2900 ms`).
2. **Pada Scene atau Video Source** (misal *Display Capture* / *Webcam*):
   - Klik kanan → **Filters** → `+` → pilih **`Music Remover Auto-Sync (Video)`**.
   - Centang **Otomatis Ikuti Delay dari Music Remover (Audio)** dan pastikan **Sync Group ID** = `default`.
3. **Pada Microphone** (jika ikut berbicara):
   - Klik kanan → **Filters** → `+` → pilih **`Music Remover Auto-Sync (Audio / Mic)`** dengan **Sync Group ID** = `default`.
4. **Tips Monitoring:**
   - Untuk telinga kamu sendiri (headphone), dengarkan audio asli langsung dari Windows/game (0 ms delay) agar tidak bingung saat berbicara/bermain.
   - Biarkan OBS mengirim hasil yang sudah difilter + di-sync ke **Stream / Recording / VOD Track**!
