# 🛡️ CineGuard - AI-Powered Auto Censor Screening & Kids-Safe Streaming Platform

An AI censor board that watches **100 % of a movie with deep-learning models**, lets an **LLM re-check only the
flagged parts**, scores every segment with **explainable rules**, recommends **U / UA / A / Cuts required**, revalidates
re-edits, issues a **digital certificate PDF** and powers a **Kids-Safe streaming player** that mutes, blurs or skips
flagged segments live without re-encoding the movie.

**Live app:** https://ai-censor-kids-safe.streamlit.app/  ·  **Domain:** Media & Entertainment / OTT / Content moderation

![architecture](reports/figures/architecture.png)

## What it does

| Step | Implementation |
|---|---|
| 1. Ingest & storage | Streamlit upload → **S3** `raw/` (or local `storage/` fallback); metadata (title, language, duration, status, version) in **RDS PostgreSQL** (or SQLite) |
| 2. Preprocessing | **FFmpeg** → mono 16 kHz WAV; **OpenCV** frames at 1 fps; **PySceneDetect** scenes; per-second perceptual hash + loudness fingerprint |
| 3. Audio Agent | **faster-whisper** (word timestamps, EN / TA / HI) → custom **multilingual profanity word list** (EN, Tamil, Tanglish, Hindi, Hinglish) + **toxicity classifier** (XLM-RoBERTa fine-tuned / TF-IDF LogReg). Output: word, start_time, end_time, toxicity_label, confidence |
| 4. Vision Agent | **MobileNetV3 + BiLSTM** violence classifier (trained on RLVS) · **YOLO11n** weapons detector (trained) · **YOLO26s** cigarette detector + MobileNet smoking classifier · **Marqo NSFW ViT** + **NudeNet** (pretrained only) · **CLIP** zero-shot gore / context. Output: scene start/end, category, confidence, boxes |
| 5. Scoring Agent | rule-based `severity = weight × confidence × duration_factor × frequency_factor` → certificate rules |
| 6. Multi-agent orchestration | **LangChain** Runnables + Tools with one shared state: preprocess → (audio ∥ vision) → **Context Verifier** (Groq LLM / vision LLM, flagged parts only) → scoring → **Certification Agent** (Groq LLM report) |
| 7. Certification & revalidation | cut list for the producer; re-edit upload → only **changed seconds** re-analysed; officer approves → **PDF certificate** (SHA-256 of the file + HMAC signature + QR) stored in S3 and RDS |
| 8. Kids-Safe player | JSON manifest (start, end, mute / blur / skip) read by a custom **HTML5 video component**; Kids / Teens profiles; original file untouched |
| 9. Deployment | Streamlit app (local + Streamlit Community Cloud); AWS S3 / RDS / EC2 switch on via environment variables (see [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md)) |

Every model / agent / human decision (timestamp, actor, score) is written to the `decisions` audit table.

## Results (held-out test data)

| Component | Spec metric | Result |
|---|---|---|
| Speech-to-text (faster-whisper) | WER | English 0.014 · Tamil 0.061 · Hindi 0.067 (small) · real film 0.39 |
| Profanity / toxicity (EN + HI + TA/Tanglish) | Precision / Recall / F1 | 0.746 / 0.890 / **0.812** (TF-IDF + word-list hybrid; 5 models compared) |
| Violence (RLVS test, per clip) | Accuracy / F1 / ROC-AUC | 0.959 / **0.961** / 0.996 (MobileNetV3 + BiLSTM) |
| Weapons detector (YOLO11n) | mAP@0.5 / Precision / Recall | **0.597** / 0.733 / 0.510 (5 CPU epochs) |
| Smoking (image level) | Precision / F1 | 0.961 / 0.859 (detector + classifier + CLIP fusion) |
| Certificate agreement | % match on test movies | **6 / 7 = 85.7 %** |
| False positives of flagged segments | before → after LLM verifier | **56.2 % → 12.0 %** |
| Timestamp accuracy | abusive words flagged within ±1 s | 80 % (violent events 100 %) |
| Processing time | per hour of movie (CPU only) | 37 min |
| Revalidation | share of re-edit re-analysed | 44.8 % (A → UA) |

Sample outputs: [Kids-Safe manifest](reports/sample_outputs/kids_safe_manifest_reel_A.json) ·
[severity report](reports/sample_outputs/severity_report_reel_A.json) ·
[LLM certification report](reports/sample_outputs/certification_report_reel_A.md) ·
[cut list](reports/sample_outputs/cut_list_reel_A.txt) ·
[digital certificate PDF](reports/sample_outputs/digital_certificate_reel_A_reedit.pdf)

Full details: [reports/Model_Evaluation_Report.md](reports/Model_Evaluation_Report.md) · data analysis:
[reports/EDA_Report.md](reports/EDA_Report.md) · executed notebook:
[notebooks/Censor_Pipeline_Walkthrough.ipynb](notebooks/Censor_Pipeline_Walkthrough.ipynb)

## Streamlit app - CineGuard (9 pages, OTT-style dark theme)

| Page | What you can do |
|---|---|
| Browse (home) | OTT shelf: featured hero, poster rows by rating (U / UA / A / under review), Kids / Teens / Adults profiles that hide unsuitable titles |
| Overview | backend status (S3/local, RDS/SQLite, Groq/rules), recent screenings, architecture |
| Censor Studio | upload a movie or pick a sample, choose language / Whisper size / lite mode / LLM, run the full pipeline with an animated 7-agent stepper |
| Review, Cuts & Certificate | AI verdict + LLM report, interactive timeline, approve / dismiss / re-label segments (re-scored by rules, audit-logged), key frames (nudity always blurred), transcript with word table, cut list download, issue certificate PDF, **revalidate a re-edit** |
| Certificates & Verify | all issued certificates; verify ID + signature + file SHA-256 |
| Kids-Safe Player | cinema view with title card, rating, content-advisory chips, mute/blur/skip counts; HTML5 player with in-player Kids-Safe toggle and Kids/Teens profile, colour-coded filter timeline, live action log, manifest download |
| Dashboard | KPIs, certificate mix, categories, severity per movie, verifier outcomes, full audit log |
| Insights | findings computed live from the screenings + model metrics, and recommendations for boards, producers and OTT platforms |
| Model Performance | every spec metric with tables, ROC / confusion matrices, WER and system metrics |

## Project structure

```
app.py                      Streamlit entry (st.navigation)
apps/                       Streamlit pages + Kids-Safe HTML5 player component
src/
  config.py                 paths, category scheme, severity weights, thresholds, certificate rules
  preprocessing/media.py    FFmpeg audio, OpenCV frames, PySceneDetect, fingerprints, clip cutting
  audio/                    transcribe (Whisper), text_clean, profanity lexicon, toxicity model, audio_agent
  vision/                   backbone (MobileNetV3), violence (BiLSTM), detectors (YOLO, NSFW, NudeNet, CLIP), vision_agent
  scoring/severity.py       rule-based severity + certificate recommendation
  agents/                   LangChain tools, orchestrator, context_verifier, certification_agent, Groq LLM wrapper
  certification/            Kids-Safe manifest, certificate PDF, review / revalidation / issuing workflow
  storage/                  S3 (local fallback) and SQLAlchemy models for RDS / SQLite
  training/                 data prep, training + evaluation of every model, test-media builder, system metrics
  eda.py                    exploratory analysis
run_pipeline.py             reproduce everything end to end
models/                     trained models + metadata (large weights downloaded at runtime)
reports/                    EDA_Report.md, Model_Evaluation_Report.md, figures/, metrics/, comparison CSVs
outputs/                    saved analyses of the test movies (analysis.json, manifest.json, key frames, certificates)
data/samples/               test movies with ground truth (*.truth.json)
data/processed/             cleaned splits + profiles (raw data is downloaded by the scripts)
notebooks/                  executed walkthrough notebook
tests/                      app smoke tests + rule unit tests
```

## Run locally

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows  (Linux/mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env                                   # add GROQ_API_KEY (optional AWS settings)
streamlit run app.py
```

Screen a movie from the command line:

```bash
python -m src.agents.orchestrator data/samples/reel_A.mp4 --title "Reel A" --whisper base
```

Reproduce training + evaluation (downloads the public datasets, ~4-6 h on a 4-thread CPU):

```bash
python run_pipeline.py            # or individual steps: python run_pipeline.py --steps text violence detector
```

## Datasets (all public, no Kaggle account needed)

| Purpose | Dataset | Use |
|---|---|---|
| Toxicity EN | Jigsaw Toxic Comment Classification (HF mirror `thesofakillers/jigsaw-toxic-comment-classification-challenge`) | fine-tune / train text classifiers |
| Toxicity HI | HASOC 2021 Hindi (HF `nikitadesai/hasoc`) | same |
| Toxicity TA / Tanglish | DravidianLangTech offensive Tamil (HF `community-datasets/offenseval_dravidian`) | same |
| Profanity list | custom, 118 unique terms EN / TA / Tanglish / HI / Hinglish (`src/audio/lexicon/profanity_lexicon.csv`) | rule layer |
| Violence | Real Life Violence Situations, 1 fps frames (HF `henriquequeirozcunha/rlvs-violence-1fps-v2`) | train violence classifier |
| Weapons | Roboflow weapon detection, YOLO/COCO boxes, CC BY 4.0 (HF `fcakyon/gun-object-detection`) | train YOLO11n |
| Smoking | `ccclllwww/smoking_img_final` (image labels) + pretrained `basant18/Smoking-detection-YOLO26s` | evaluate / train classifier |
| Nudity | pretrained `Marqo/nsfw-image-detection-384` + NudeNet - **no training on explicit data** | inference only |
| Test movies | Blender open movies (Big Buck Bunny, Sintel, Tears of Steel - CC BY) + synthetic reels (TTS dialogue + RLVS **test-split** fights) with word-level ground truth | system metrics |

## Assumptions, limitations, model choices

* **CPU-only development machine** (i5-7200U, 8 GB, no GPU): XLM-R is fine-tuned on its top 4 layers for 1 epoch;
  VideoMAE fine-tuning is replaced by MobileNetV3 + BiLSTM (the spec's CPU-friendly alternative); Whisper `base` is the
  default. On a GPU EC2 instance switch to Whisper large-v3 / VideoMAE via the same interfaces.
* **Streamlit Community Cloud** has ~2.7 GB RAM, so uploads there run in *lite mode* (Whisper tiny, TF-IDF toxicity,
  no CLIP / NudeNet). The bundled test movies were analysed locally with the full pipeline and their outputs ship with the repo.
* **Domain shift fix:** the RLVS violence model (real-life footage) fired on cartoons; it is fused with CLIP zero-shot
  context (weights chosen on validation) - same RLVS test F1, cartoon false alarms 63 % → 0 %.
* **Groq models:** `openai/gpt-oss-120b` (dialogue verifier + report) and `qwen/qwen3.8-27b` (frame verifier). The free
  tier allows ~200 k vision tokens per day; a CLIP pre-filter dismisses obviously safe frames before the VLM, and when
  the quota is used up the verifier falls back to rules automatically.
* **Groq**: the Context Verifier and the Certification Agent use Groq models through LangChain; without `GROQ_API_KEY`
  they fall back to transparent rules / a template, so the app always works. Nudity frames are **never** sent to an
  external API - they are verified locally by model agreement.
* **AWS**: S3 / RDS are used automatically when `S3_BUCKET` / `DATABASE_URL` are set; otherwise the same code writes to
  `storage/` and SQLite. EC2 setup steps: [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md).
* The pretrained ViT violence model was trained on the whole RLVS dataset, so its score on our RLVS test split is
  optimistic (possible leakage) - reported for reference only; it is not used in the pipeline.
* Human ratings of the test movies are the author's ratings following CBFC-style guidelines; synthetic reels have
  exact ground truth by construction. Ratings are recommendations for a human officer, not legal certificates.
* Tamil ASR quality is the weakest link (see WER table); Tanglish slang spelled phonetically by Whisper is handled by
  transliteration rules in `src/audio/text_clean.py` and lexicon variants.

## Security

`.env`, AWS keys and large weights are git-ignored. Certificates are signed with `CERT_SECRET` (HMAC-SHA256).
