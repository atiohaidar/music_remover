# Music Remover HP (percobaan)

Versi untuk Microsoft Edge di Android. `chrome.tabCapture` tidak ada di Android, jadi suaranya diambil langsung dari `<video>` di halaman. Mesin dan modelnya dipakai bersama dengan `chrome_extension/`.

```bash
python setup_extension.py            # unduh pustaka dan model
python tools/build_mobile.py dist/hp # susun folder extension
chromium --pack-extension=dist/hp    # jadi dist/hp.crx
```

Batasan: video ber-DRM tidak bisa, situs yang menyimpan video di domain lain tanpa izin CORS tidak bisa, dan belum pernah dicoba di HP asli.
