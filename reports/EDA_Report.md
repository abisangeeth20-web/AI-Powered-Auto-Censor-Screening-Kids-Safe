# EDA Report - AI Auto Censor Screening & Kids-Safe

All numbers come from `src/eda.py`, `src/training/prepare_*.py` (saved in `reports/eda_summary.json`,
`data/processed/*_profile.json`). Figures are in `reports/figures/`.

## 1. Toxicity text data (Audio Agent classifier)

| Source | Language | Raw rows | Raw toxic share | After cleaning + balancing (train / val / test) |
|---|---|---|---|---|
| Jigsaw Toxic Comments | English | 159,571 | 10.2 % | 4,900 / 1,050 / 1,050 |
| HASOC 2021 (conversational) | Hindi (Devanagari + Hinglish) | 4,914 | 51.4 % | 3,399 / 729 / 729 |
| DravidianLangTech offensive | Tamil script + Tanglish | 37,901 (after dropping 'not-Tamil') | 24.5 % | 3,500 / 750 / 750 |
| **Total** | | **202,386** | | **11,799 / 2,529 / 2,529** |

**Cleaning steps** (`src/audio/text_clean.py`, `src/training/prepare_text.py`)
* No null texts in any source. 15 texts became empty after cleaning and were dropped.
* Noise removal: HTML entities, URLs (incl. HASOC's broken `httpst.co…`), @mentions, `RT` prefixes, `#` signs,
  emojis / symbols (Tamil and Devanagari letters are kept), letters repeated 3+ times squashed (`deyyyy → deyy`).
* Transliteration handling: a Tanglish / Hinglish spelling map normalises variants before features are built
  (`ommaala / omala → ommala`, `bhenchod / benchod → behenchod`, `f*ck / fck → fuck`, Whisper's phonetic spellings such as
  `ota → otha`, `lusu → loosu`). The same function runs on Whisper transcripts at inference.
* HASOC is conversational (parent tweet + `COMMENT` reply); the label belongs to the last reply, so only that part is kept.
* 1,240 exact duplicates (after cleaning) removed and **39 texts with conflicting labels** dropped entirely - this also
  prevents the same sentence from landing in train and test (**train/test overlap = 0**).
* Class balance: each (source, class) is capped (Jigsaw 3,500, HASOC 2,600, Dravidian 2,500 per class) so that the
  model does not learn "English = toxic"; split 70 / 15 / 15 stratified by source × label (spec).

![text EDA](figures/eda_text.png)

**Findings**
* Texts are short: median 9 words (Tamil), 16 (Hindi), 30 (English) - close to the length of a Whisper segment,
  which is what the classifier sees at inference.
* Jigsaw toxic sub-types (train+val+test, multi-label): toxic 3,291 · obscene 1,838 · insult 1,739 · severe 364 ·
  identity hate 313 · threat 101.
* **The custom word list alone matches 57 % of English toxic texts but only 7 % of Tamil and 6 % of Hindi offensive
  texts** (≤ 2 % of clean texts in every language). Offensive Indian-language comments are mostly insults without
  swear words → a learned classifier is required, the lexicon is a high-precision safety net.

## 2. Custom multilingual profanity list

124 rows / **118 unique terms after spelling normalisation** (`src/audio/lexicon/profanity_lexicon.csv`):
English 39 · Hinglish 30 · Tanglish 27 · Tamil script 12 · Devanagari 10 (74 strong, 44 mild). The rows include
phonetic spellings that Whisper produces for Hinglish/Tanglish slurs (e.g. "mother jodh", "ben jodh", "thevidya"). Phrase-only terms (`hell`, `panni`, `bc`, `mc`) avoid false positives such as
"hello" or the Tamil verb *panni* ("did"); obfuscations (`f*ck`, `sh!t`, `fuuuck`) are matched by generated regexes.

## 3. Violence - RLVS (Real Life Violence Situations)

| Split | Clips | Violent clips | Frames (1 fps) |
|---|---|---|---|
| train | 1,366 | 700 | 7,586 |
| validation | 293 | 150 | 1,494 |
| test | 292 | 150 | 1,621 |

* Clips are short (median 5 s → 5 frames at 1 fps; max 137 frames); classes are balanced (≈ 51 % violent).
* No clip appears in more than one split (**video overlap train/test = 0**), so frames of one video never leak.
* Pre-processing: resize 224×224, ImageNet normalisation; augmentation for train only: horizontal flip + brightness ×1.35
  (spec), i.e. 3 feature sequences per training clip.

![RLVS samples](figures/eda_rlvs_samples.png)

## 4. Weapons - object detection (YOLO format)

Roboflow weapon dataset (CC BY 4.0), 416×416 images, 4 classes. The Roboflow `valid` split was divided 50/50 into
val (440 images) and test (465 images); train has 3,761 images.

| Class | train boxes | val boxes | test boxes |
|---|---|---|---|
| grenade | 1,413 | 156 | 165 |
| knife | 845 | 115 | 100 |
| pistol | 1,010 | 109 | 114 |
| rifle | 1,226 | 142 | 161 |

Median box covers 13.6 % of the image (large, centred objects - easier than weapons in film frames, see limitations).

![weapons](figures/eda_weapons.png)

## 5. Smoking

`ccclllwww/smoking_img_final`: train 1,701 smoking / 928 not smoking, test 188 / 103 (image-level labels, no boxes).
15 % of train is held out as validation for threshold tuning. Bounding boxes for cigarettes come from the pretrained
YOLO26s cigarette detector; the dataset is used to evaluate it and to train a MobileNet + LogReg classifier.

## 6. Nudity

Spec: *pretrained NudeNet only - no training on explicit data*. No explicit dataset was downloaded or inspected.
Frames are scored by the pretrained Marqo NSFW ViT; NudeNet only provides blur boxes; flagged frames are shown blurred
in the app and are never sent to an external LLM.

## 7. Test movies with ground truth

| File | Length | Content | Expected rating |
|---|---|---|---|
| reel_U.mp4 | 45 s | cartoon + clean dialogue (EN / TA / HI) | U |
| reel_UA.mp4 | 55 s | mild words (EN, Tanglish, Tamil) + 10 s real fight footage (RLVS test split) | UA |
| reel_A.mp4 | 78 s | 5 strong-abuse lines (EN, Tanglish, Hinglish) + 20 s fight footage | A |
| reel_A_reedit.mp4 | 58 s | reel_A with strong lines muted and fight removed (revalidation test) | UA |
| big_buck_bunny_3min.mp4 | 180 s | animated comedy | U |
| sintel_trailer.mp4 | 52 s | fantasy fight, blood | UA |
| tears_of_steel.mp4 | 12 min | sci-fi gun battle, mild language | UA |

Dialogue in the reels is neural TTS (edge-tts) with word-level timing, so every abusive word has an exact start/end
time (`data/samples/*.truth.json`) - used for the ±1 s timestamp-accuracy and false-positive metrics.
