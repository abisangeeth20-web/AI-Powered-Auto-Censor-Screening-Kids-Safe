# Model Evaluation Report - AI Auto Censor Screening & Kids-Safe

Every number below is produced by the scripts in `src/training/` on **held-out test data** (never used for training
or threshold selection; thresholds are tuned on the validation split by F1). Raw metrics: `reports/metrics/*.json`,
comparison tables: `reports/*_comparison.csv`, figures: `reports/figures/`.
Hardware: Intel i5-7200U (2 cores / 4 threads), 8 GB RAM, **no GPU**.

## 1. Profanity / toxicity classifier (Audio Agent) - Precision, Recall, F1

Test set: 2,529 texts (EN 1,050 · HI 729 · TA/Tanglish 750), balanced.

| Model | Precision | Recall | F1 | ROC-AUC | F1 EN | F1 HI | F1 TA | val F1 |
|---|---|---|---|---|---|---|---|---|
| **Hybrid: TF-IDF LogReg + word list (deployed)** | 0.746 | 0.890 | **0.812** | 0.884 | 0.883 | 0.748 | 0.782 | 0.814 |
| TF-IDF (word 1-2 + char 2-5) + Linear SVM | 0.741 | 0.896 | 0.811 | 0.879 | 0.883 | 0.747 | 0.783 | 0.811 |
| TF-IDF + Logistic Regression (C = 1) | 0.747 | 0.877 | 0.807 | 0.876 | 0.873 | 0.747 | 0.780 | 0.808 |
| XLM-RoBERTa-base, top-4 layers fine-tuned, 1 epoch | 0.691 | 0.886 | 0.776 | 0.862 | **0.897** | 0.684 | 0.721 | 0.793 |
| unitary/toxic-bert (Detoxify) pretrained, no training | **0.832** | 0.615 | 0.707 | 0.839 | **0.971** | 0.461 | 0.473 | 0.703 |
| Custom word list only | **0.959** | 0.260 | 0.409 | 0.625 | 0.695 | 0.111 | 0.119 | 0.407 |

Hybrid confusion matrix (test): TN 868 · FP 386 · FN 140 · TP 1,135.

* **Selection:** highest validation F1 among models with saved weights → TF-IDF LogReg; at inference the score is
  `max(model probability, word-list score)` with a validation-tuned threshold of 0.41. The hybrid adds +0.5 F1 points
  and, more importantly, gives the **exact word + timestamp** for muting.
* **Why not XLM-R?** On a CPU only the top 4 of 12 layers could be fine-tuned for one epoch (82 min). It is the best
  model on English (F1 0.90) but under-fits Hindi / Tamil, where the character n-grams of TF-IDF capture Tanglish /
  Hinglish spellings better. With a GPU (full fine-tuning, 3-4 epochs) XLM-R is expected to overtake TF-IDF; the
  code path (`models/toxicity/xlmr`, `deployed_model = xlmr_finetuned`) is already in place.
* The English-only Detoxify model is excellent on English (0.97) but collapses on Indian languages → a multilingual
  model is necessary.
* The word list alone has 0.96 precision but only 0.26 recall: perfect as a high-confidence layer, useless alone.
* Recall is deliberately favoured (0.89): false positives are cheap because the **Context Verifier** LLM re-checks
  every audio flag (it correctly dismissed "we will *kill it* at the concert" while keeping "dei *lusu*").

![toxicity](figures/toxicity_comparison.png) ![roc](figures/toxicity_roc.png) ![cm](figures/toxicity_confusion.png)

## 2. Violence classifier (Vision Agent) - Accuracy, F1, ROC-AUC

RLVS test split: 292 clips (150 violent), evaluated per clip. Features: frozen MobileNetV3-Large (ImageNet) at 1 fps,
224×224, train augmented with flip + brightness.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | val F1 |
|---|---|---|---|---|---|---|
| **MobileNetV3 + BiLSTM (deployed)** | 0.959 | 0.931 | 0.993 | 0.961 | 0.996 | **0.968** |
| MobileNetV3 mean-pool + LogReg | 0.973 | 0.961 | 0.987 | 0.974 | 0.998 | 0.964 |
| MobileNetV3 mean-pool + MLP | 0.959 | 0.937 | 0.987 | 0.961 | 0.997 | 0.964 |
| ViT-base pretrained (jaranohaal), no training | 0.490 | 0.511 | 0.160 | 0.244 | 0.442 | 0.680 |

* The BiLSTM was selected by **validation F1** (model selection never looks at test). On test the simpler mean-pool
  LogReg is 1.3 points higher - the three trained models are statistically indistinguishable on 292 clips; the LSTM
  is kept because it models the 5-second temporal window used on movies (sliding window, stride 1 s).
* Recall 0.99 / precision 0.93: the deployed threshold (0.59) favours catching violence; false alarms are cleaned by
  the Context Verifier.
* **Leakage check:** clips never span splits (video overlap = 0); augmentation only on train. The pretrained ViT was
  fine-tuned by its author on the full RLVS dataset (different split), which could inflate its score - in practice it
  is near chance on our 1 fps frames (its label mapping is undocumented and it was trained on different frame
  sampling), so it is reported for reference only and not used.
* VideoMAE fine-tuning (spec option) is not feasible on this CPU; the same `violence_per_second()` interface can
  host it on a GPU instance.

![violence](figures/violence_comparison.png) ![roc](figures/violence_roc.png) ![cm](figures/violence_confusion.png)

## 3. Object detection - weapons (mAP@0.5, Precision, Recall)

YOLO11n (COCO-pretrained) fine-tuned on 3,761 images, 5 epochs at 320 px on CPU (~13 min / epoch).
Test = 465 images never used for training or model selection.

| Split | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|---|
| val (440 img) | 0.602 | 0.424 | 0.683 | 0.536 |
| **test (465 img)** | **0.597** | 0.396 | **0.733** | 0.510 |

mAP@0.5 per class (test): grenade 0.863 · pistol 0.561 · rifle 0.548 · knife 0.415.

* mAP was still rising steeply at the last epoch (0.36 → 0.30 → 0.36 → 0.51 → 0.60), i.e. the model is
  **under-trained because of the CPU budget**, not saturated; 50-100 epochs on a GPU EC2 instance is the obvious next
  step. Knives (thin, often partly hidden) are the hardest class.
* In the pipeline a weapon flag is only a 2-weight category and every weapon segment goes through the CLIP pre-filter
  and the vision LLM, so the moderate recall mainly means some weapons are not blurred in Kids-Safe mode.

![weapons](figures/weapons_results.png) ![cm](figures/weapons_confusion.png)

## 3b. CLIP context fusion (fix for a domain-shift problem found in system testing)

The first end-to-end run showed that the RLVS violence model (trained on real-life CCTV/phone footage) scores
**63 % of the seconds of Big Buck Bunny** (a harmless cartoon) as violent, and the smoking ensemble flags 76 % of them
(its threshold was tuned on a dataset where 65 % of images contain smoking). Following the spec's *CLIP context check*,
the detector score is fused with CLIP's zero-shot share of the category versus "safe" prompts:
`fused = w·detector + (1-w)·CLIP(cat)/(CLIP(cat)+CLIP(safe))`. `w` and the threshold were chosen **on validation only**
(smoking: lowest threshold with validation precision ≥ 0.95, because smoking is rare in films).

| | Test F1 before | Test F1 after | ROC-AUC after | Cartoon seconds flagged before → after |
|---|---|---|---|---|
| Violence (w = 0.6, thr 0.65) | 0.961 | 0.961 | 0.996 | **63 % → 0 %** |
| Smoking (w = 0.8, thr 0.43) | 0.856 | 0.859 (precision 0.961) | 0.930 | **76 % → 5 %** |

Accuracy on the original test sets is unchanged while false alarms on out-of-domain (animated) footage disappear.

## 4. Smoking / drugs

Independent image set (`ccclllwww/smoking_img_final`): test 291 images (188 smoking). Image-level metrics because
the set has no boxes.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Ensemble mean (deployed)** | 0.814 | 0.856 | 0.856 | **0.856** | **0.874** |
| MobileNetV3 + LogReg (trained here) | 0.797 | 0.827 | 0.867 | 0.847 | 0.865 |
| YOLO26s cigarette detector (pretrained, max box conf) | 0.574 | 0.864 | 0.404 | 0.551 | 0.683 |

The cigarette detector is precise but misses smoking scenes where the cigarette is tiny or hidden (smoke, vape, pipe);
the scene classifier sees context. Averaging both gives the best F1. The detector still provides the boxes for blurring.
The detector's own card reports mAP@0.5 = 0.88 on its validation set (not re-measured here - no box labels).

## 5. Nudity

Pretrained only (spec): Marqo/nsfw-image-detection-384 (ViT-tiny, published 98.6 % accuracy on 220 k images) scores
frames; NudeNet provides body-part boxes for blur masks. Not trained or evaluated on explicit data by design.
Flagged frames are blurred in the UI and never sent to the external LLM.

## 6. Speech-to-text - Word Error Rate

faster-whisper int8 on CPU. TTS set = 14 scripted utterances; Tears of Steel = 76 subtitle lines of real film audio
(music + effects).

| Test set | tiny | base | small |
|---|---|---|---|
| English (TTS) | 0.097 | 0.083 | **0.014** |
| Tamil script (TTS) | 0.394 | 3.697 † | **0.061** |
| Hindi (TTS) | 1.000 | 1.000 | **0.067** |
| Tanglish (TTS, English voice) | 0.600 | 0.467 | 0.467 |
| Hinglish (TTS) | 1.000 | 1.200 | 1.000 |
| Tears of Steel (real film, EN) | 0.485 | 0.437 | **0.395** |

† Whisper base hallucinated repeated text on Tamil (WER > 1 counts insertions).
* `small` is clearly best; `base` is the CPU default for speed, `small` is recommended for Tamil/Hindi titles.
* Code-mixed Tanglish/Hinglish WER stays high because Whisper writes slang phonetically ("Mother Jodh" for
  *madarchod*, "Ota" for *otha*). The pipeline compensates with transliteration rules and phonetic lexicon variants -
  the abusive words are still caught (see system metrics) even when WER is high.
* Film WER (0.40-0.49) is inflated by subtitle paraphrasing and dialogue under music.

![wer](figures/asr_wer.png)

## 7. System metrics (end-to-end multi-agent pipeline)

7 test movies (4 synthetic reels with word-level ground truth + 3 Blender open movies with a human rating), full
pipeline: Whisper base, all vision models, Groq `openai/gpt-oss-120b` verifier for dialogue, Groq
`qwen/qwen3.8-27b` vision verifier + CLIP pre-filter for frames, rule-based scoring.

| Metric | Result |
|---|---|
| **Certificate agreement with human rating** | **6 / 7 = 85.7 %** |
| **False-positive rate of flagged segments** - before verification → after | **56.2 % → 12.0 %** |
| Abusive words flagged within ±1 s (ground-truth words) | 80.0 % (28 / 35) |
| Violent events flagged within ±1 s | 100 % (2 / 2) |
| Mean start error of word-level mute (lexicon hits) | 0.32-0.41 s |
| Processing time per hour of movie (CPU only) | 37 min (≈ 0.6 × real time) |
| Revalidation of the re-edit | only **44.8 %** of the runtime re-analysed, 15 removed segments dropped, A → UA |

| Movie | Expected | Predicted | Flags before → after verifier | FP rate before → after |
|---|---|---|---|---|
| reel_U | U | **U** ✅ | 7 → 0 | 100 % → 0 % |
| reel_UA | UA | **UA** ✅ | 15 → 7 | 60 % → 14 % |
| reel_A | A | **A** ✅ | 29 → 14 | 38 % → 14 % |
| reel_A_reedit (revalidation) | UA | **UA** ✅ | 13 → 4 | 69 % → 0 % |
| Big Buck Bunny (3 min) | U | **U** ✅ | 29 → 0 | - |
| Sintel trailer | UA | **UA** ✅ | 5 → 2 | - |
| Tears of Steel (12 min) | UA | Cuts required ❌ | 128 → 76 | - |

**The miss (Tears of Steel).** The film is a long sci-fi gun battle: two 20-24 s fight sequences reach severity
13.7 / 12.8 (weight 3 × conf 0.85 × duration 1.7-1.8 × frequency 3.0 because there are 18 violent segments), above
the "cuts required" rule of 12, and CLIP labels red-lit robot scenes as "blood and gore" (16 segments). The Groq free
tier's **daily vision-token quota (200 k tokens/day) was exhausted** during this run, so those frames fell back to the
CLIP-based rules instead of the vision LLM (which, while quota was available, correctly dismissed every false
cartoon frame in the reel and Big Buck Bunny runs). We deliberately did
**not** retune the rules on this test movie (that would be fitting the test set); the documented fixes are (1) a paid /
higher Groq tier or a local VLM on a GPU EC2 instance so every visual flag gets LLM review, and (2) calibrating the
"cuts" threshold on a larger set of officially rated films.

**Ablation - what the verifier buys.** Before verification more than half of all flags are false (cartoon frames,
TTS sentences like "enjoy the journey with your family" scored as mildly toxic). After the Context Verifier only 12 %
remain, and the dialogue LLM also *re-grades* severity (e.g. "kill it at the concert" dismissed, "lusu" kept as mild).
Missed words are mostly Hinglish slurs that Whisper base transcribes beyond recognition ("Chukkar, Mother Jodh") - the
WER table shows Whisper small fixes most of these.

## 8. Leakage & validity checks (summary)

* Text: de-duplicated after normalisation, conflicting labels removed, train/test overlap = 0.
* RLVS: split by video; no clip in two splits; augmentation on train only.
* Weapons: Roboflow train vs valid split kept; valid divided into val / test before training.
* Synthetic test reels use RLVS **test-split** clips only and TTS voices never seen in training.
* Thresholds tuned on validation; test used once per model.
