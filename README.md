# PSL Agent: Pakistan Sign Language → text → speech

Recognises Pakistan Sign Language (PSL) signs from a **webcam** or an **uploaded video**,
shows them as text in **English, Roman Urdu or Urdu**, and speaks the result aloud.

```
video frame ─► MediaPipe Holistic (pose + face + hands) ─► sign segmentation (hands up / down)
            ─► body-relative normalisation ─► Transformer classifier (GPU)
            ─► confidence + similarity check (rejects unknown signs) ─► sentence ─► TTS
```

## Quick start

```powershell
.venv\Scripts\activate
streamlit run app.py          # opens http://localhost:8501
```

### Rebuilding the model from scratch

```powershell
# 1. Download dictionary videos (the dataset repo's scraper; --categories was added by us)
cd psl_dataset
python scripts\psl_scraper.py --categories pronouns,colors,verbs,adverbs,prepositions,sentences,family-marriage,food-general,drinks,numbers,calendar-time,fruits
cd ..
# 2. MediaPipe features (parallel, repo format) + per-repetition sign segments
python scripts\build_dataset.py
# 3. Honest evaluation + unknown-sign threshold calibration, then the final model
python scripts\train.py --mode calib
python scripts\train.py --mode final
```

Leave out `--categories` to download the whole dictionary (about 6,500 words). The same
steps then train on it.

## Project layout

| Path | What it is |
|---|---|
| `psl_dataset/` | Cloned [Mustafahubs/psl-sign-language-dataset](https://github.com/Mustafahubs/psl-sign-language-dataset): scraper + MediaPipe feature extractor. Its frame layout (`build_frame_vector`) is reused unchanged. |
| `psl_agent/landmarks.py` | MediaPipe Holistic wrapper; turns the repo's 560-value frames into 53 compact points. |
| `psl_agent/features.py` | Sign segmentation, shoulder-based normalisation, resampling, model features. |
| `psl_agent/augment.py` | GPU augmentation: time warp, mirroring for left-handed signers, rotation and scale, hand-shape jitter, noise, dropped detections. |
| `psl_agent/model.py` | Transformer encoder with a cosine classifier. |
| `psl_agent/recognizer.py` | Prediction, vocabulary filter, unknown-sign rejection. |
| `psl_agent/segmenter.py` | Streaming segmentation for webcam and video. |
| `psl_agent/sentence.py` | Recognised signs → sentence (never adds words). |
| `psl_agent/tts.py` | Edge neural voices (English `en-US`, Urdu `ur-PK`), with gTTS as a fallback. |
| `scripts/build_dataset.py`, `scripts/train.py` | Data build and training. |
| `models/` | `psl_transformer.pt` (app model), `calibration.json` (measured accuracy). |

## How it uses the dataset

* The **labels are the dictionary's own** (`word_english`, `word_urdu`, `word_roman`, `category_slug`
  from `dataset_manifest.csv`). Every dictionary entry (`word_id`) is one class.
* Each dictionary video shows the sign **twice**, with the hands leaving the frame in between. The
  segmenter splits these into separate examples. Evaluation trains on the first repetition and tests
  on the second, which the model never saw.
* 10% of words are hidden completely during calibration, to measure how often a sign the model
  doesn't know gets wrongly accepted. The thresholds are set so that this stays at 10% or below.

Measured results are in `models/calibration.json` and in the app sidebar.

## Limitations (please read)

1. **One signer per word.** The dictionary has a single recording, from a single person, for almost
   every word. The measured accuracy is for that same person. For other people (you), accuracy will
   be **noticeably lower**, and it can't be measured without recordings of other signers. Augmentation
   and body-relative features reduce the gap but don't close it.
2. **Isolated signs only.** Lower your hands between signs. Continuous, fluent signing would need
   sentence-level training data, which this dataset doesn't have.
3. **No grammar.** PSL grammar differs from English and Urdu. The output is the signed words in order
   (e.g. "You tea milk."). The app deliberately doesn't rewrite them into a fuller sentence, so it never
   adds words that weren't signed.
4. **Vocabulary.** Only the categories that were downloaded and trained (see the app's Vocabulary
   tab). Anything else is shown as *not recognised*, never guessed. Limiting the vocabulary to a few
   categories in the sidebar improves accuracy.
5. **Facial expressions** are only coarsely represented (5 face anchor points). Signs that differ only
   by facial expression can be confused.
6. **Speech needs internet** (Edge / Google TTS). There is no Roman Urdu voice, so Roman Urdu output
   is spoken with the Urdu voice, using the dictionary's Urdu script.
7. **Performance.** MediaPipe runs on the CPU (its Python GPU support doesn't work on Windows). The
   classifier runs on the RTX 4050. Live: about 15–25 fps at 640×480.

## Licence and data rights

* `psl_dataset/` pipeline code: MIT (see `psl_dataset/LICENSE`).
* **Videos, glosses and translations belong to the PSL dictionary ([psl.org.pk](https://psl.org.pk),
  Family Educational Services Foundation).** They are used here for research and education only.
  Downloaded videos and features are not committed to git (`.gitignore`), and the model trained on
  them shouldn't be redistributed or used commercially without the PSL organisation's permission.
* The scraper is rate-limited and identifies itself honestly, as the dataset repo intends.
