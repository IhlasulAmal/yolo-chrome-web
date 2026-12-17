# YOLO Vehicle Classifier Pro (Streamlit)

Aplikasi web Streamlit untuk mendeteksi dan menghitung kendaraan secara real-time menggunakan **YOLOv8**, dari video unggahan maupun kamera langsung di browser (Google Chrome).

## Fitur

- **Pilih model YOLOv8** dari sidebar: Nano (paling cepat), Small (seimbang), atau Medium (lebih akurat).
- **Mode unggah video (.mp4)**: video diproses frame demi frame, hasil anotasi diputar ulang di pemutar video bawaan browser, lengkap dengan log deteksi per frame dan total kendaraan per jenis.
- **Mode kamera langsung**: deteksi real-time dari webcam lewat WebRTC (`streamlit-webrtc`) dengan penghitung kendaraan yang sedang terlihat.
- **Kelas kendaraan**: Sepeda, Mobil, Motor, Bus, dan Truk (kelas COCO), dengan confidence threshold 0.25.

## Cara Menjalankan

1. Pasang dependensi:

   ```bash
   pip install -r requirement.txt
   ```

2. Pastikan **FFmpeg** terpasang dan ada di PATH. FFmpeg dipakai untuk mengonversi video hasil deteksi ke H.264 supaya bisa diputar di Chrome.

3. Jalankan aplikasi:

   ```bash
   streamlit run app_web.py
   ```

4. Buka alamat yang ditampilkan Streamlit (biasanya `http://localhost:8501`). Untuk mode kamera, izinkan akses webcam di browser lalu tekan **START**.

> Bobot model (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) akan diunduh otomatis oleh Ultralytics saat pertama kali dipakai.

## Struktur

```text
yolo-chrome-web/
├── app_web.py        # Aplikasi Streamlit
└── requirement.txt   # Dependensi Python
```

## Teknologi

Python · Streamlit · Ultralytics YOLOv8 · OpenCV · streamlit-webrtc · PyAV · FFmpeg
