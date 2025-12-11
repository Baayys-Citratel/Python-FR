# Face Recognition Microservice (FastAPI + OpenCV + MediaPipe + ONNX)

Microservice Python untuk kebutuhan:

- ✅ Face Recognition (embedding + similarity)
- ✅ Anti Spoofing (ONNX Model, input 128x128)
- ✅ Head Pose Detection (yaw, pitch, roll)
- ✅ Eye Open Detection (EAR)
- ✅ Terintegrasi dengan Laravel via HTTP API
- ✅ Real-time camera capture dari browser

Project ini dirancang sebagai **backend service terpisah** untuk aplikasi Laravel berbasis face recognition (login, absensi, dll).

---

## 🚀 Arsitektur Sistem

```text
Browser (Camera)
        |
        v
   Laravel (PHP)
        |
        v
Python FastAPI Microservice
        |
        +-- Anti Spoof (ONNX)
        +-- Pose Detection (MediaPipe)
        +-- Eye Detection (EAR)
        +-- Face Recognition (face_recognition / dlib)

uvicorn app:app --reload --host 0.0.0.0 --port 8000
.\venv\Scripts\Activate.ps1