# DeepFusionNet AI Image Detector — Portable Edition

> AI-generated image detection using a three-branch fusion model (CNN + ViT + Frequency Analysis)

## 📂 ফোল্ডার স্ট্রাকচার

```
DeepFusionNet_Portable/
├── START.bat              ← Windows: ডাবল-ক্লিক করলেই চালু
├── start.sh               ← Linux/Mac: bash start.sh
├── run.py                 ← Python launcher (backend + frontend একসাথে)
├── requirements.txt       ← Python dependencies
├── backend/               ← FastAPI backend (prediction API)
├── website_export/        ← Model architecture + config
├── checkpoints/           ← Trained model weights (hybrid_finetuned_v2.pt)
└── frontend_dist/         ← Built React UI (static files)
```

## 🚀 কিভাবে চালাবেন

### Windows
1. **Python 3.10+** ইনস্টল করুন (https://python.org)
2. `DeepFusionNet_Portable` ফোল্ডারে যান
3. **`START.bat`** ডাবল-ক্লিক করুন
4. প্রথমবার কিছুক্ষণ সময় নেবে (dependencies ইনস্টল হবে)
5. ব্রাউজারে **http://localhost:8000** ওপেন করুন

### Linux / Mac
```bash
cd DeepFusionNet_Portable
chmod +x start.sh
./start.sh
```

### Manual (যেকোনো OS)
```bash
cd DeepFusionNet_Portable
python -m venv .venv

# Windows:
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run.py

# Linux/Mac:
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

## ☁️ Deploy on Railway
1. Push this project to GitHub, then create a Railway account and choose **New Project → Deploy from GitHub repo**.
2. Select this repository. Railway detects Python dependencies from `requirements.txt`.
3. In the service settings, set the **Start Command** to `python run.py`.
4. Set the **Healthcheck Path** to `/health`, then deploy and generate a public domain.
5. Select a service plan with enough memory for the PyTorch model. Model loading happens during startup.

The app listens on Railway's `PORT` and serves both the UI and prediction API from the same domain.
The checkpoint is stored with Git LFS; if startup logs say the checkpoint is missing or invalid, verify
that the Railway source checkout downloaded the actual `.pt` file rather than the small LFS pointer.

## 🌐 ব্যবহার
- ব্রাউজারে **http://localhost:8000** যান
- JPG, PNG, বা WEBP ইমেজ আপলোড করুন
- **Analyze image** বাটনে ক্লিক করুন
- মডেল বলবে ছবিটি **REAL** না **AI-GENERATED**

## ⚙️ মডেল তথ্য
- **Architecture:** HybridFusionNet (EfficientNetV2-S + ViT-B/16 + Frequency Branch + Gated Fusion)
- **Checkpoint:** `hybrid_finetuned_v2.pt` (calibrated for outside/real-world images)
- **Decision threshold:** 0.46 (mean P(Fake) across multi-crop patches)
- **Training data:** CIFAKE 32×32 + Yonsei fine-tuning set

## ⚠️ সীমাবদ্ধতা
- মডেলটি CIFAKE ডেটাসেটে ট্রেইন করা (32×32 ইমেজ)
- সব ধরনের AI-generated ইমেজ ১০০% সঠিকভাবে ধরা সম্ভব নয়
- বর্ডারলাইন কেসে (~50%) ফলাফল অনিশ্চিত হতে পারে
- এটি মডেলের অনুমান, প্রমাণ নয়
