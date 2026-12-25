# PSL Agent — Roadmap

Goal: webcam → Pakistan Sign Language → **written text** (no speech).

## Core approach (and why)

Don't train on raw video frames. Use **landmarks**:

```
Webcam frame → MediaPipe (hands + pose + face points) → sequence of keypoints
            → small sequence model (GRU / Transformer) → sign label ("salam", "pani", ...)
            → sentence builder (rules or LLM) → "Assalam-o-Alaikum, I want water."
```

- A frame is ~1M pixels; landmarks are ~150 numbers. Models train in minutes, not days.
- Works with small datasets (30–50 clips per sign is enough to start).
- Runs in real time on a laptop CPU.
- Less sensitive to background, lighting and skin tone.

## Where to train

| Option | Verdict |
|---|---|
| **Your laptop (RTX 4050, 6 GB)** | **Use this.** Landmark models are tiny; a full training run takes minutes. No uploads, no session timeouts. |
| Kaggle Notebooks | Backup. Free ~30 GPU-hours/week, persistent datasets. Better than Colab free. |
| Google Colab | Only needed if you later fine-tune a heavy video model (VideoMAE, I3D). Free tier disconnects often. |

## Tools

| Purpose | Tool |
|---|---|
| Keypoint extraction | MediaPipe (Holistic / Hand + Pose landmarkers) |
| Camera + video | OpenCV |
| Model training | PyTorch (CUDA) |
| Data handling | NumPy, pandas |
| Evaluation | scikit-learn (confusion matrix, F1) |
| Training curves | TensorBoard, matplotlib |
| Experiments | Jupyter |
| Sentence formation (phase 5) | Rules first, then an LLM API to turn glosses into grammatical English/Urdu |
| App UI (phase 6) | Streamlit or Gradio (quick); later a web or mobile app |

## Phases

### Phase 0: Setup ✅
- `.venv` with PyTorch CUDA, MediaPipe, OpenCV and the rest (see `requirements.txt`).
- `python start.py` should print `CUDA Available: True`.

### Phase 1: Data (the hardest part)
PSL has very little public data. Plan to **record your own** and add public sets where possible.
- Public sources to check: PSL alphabet image sets on Kaggle, the PkSLMNM dataset (research), and Deaf Reach's PSL dictionary videos at psl.org.pk (check the license before using them).
- **Start small: 10–20 common words** (salam, shukriya, haan, nahi, pani, khana, madad, ghar, school, naam...).
- Record **30–50 clips per sign**, ~2 seconds each, with **at least 3–5 different people**, different backgrounds and lighting.
- Write a recording script: press a key, it records N frames and saves the landmarks as `.npy` into `data/<sign>/<clip>.npy`.
- Also record a **"none / idle"** class so the model learns when no sign is being made.

### Phase 2: Preprocessing
- Normalize landmarks: centre them on the shoulders or wrist and scale by shoulder width, so position and distance from the camera don't matter.
- Pad or trim every clip to a fixed length (e.g. 30 frames).
- Augment: small rotations, scaling, mirroring (careful: mirroring can change a sign's meaning), time stretching, frame dropout.
- Split train/val/test **by person**, not by clip, so the model is tested on a signer it hasn't seen.

### Phase 3: Model v1: isolated sign recognition
- Baseline: 2-layer GRU/LSTM → softmax over the sign classes.
- Then try a small Transformer encoder, which is usually better.
- Target: >90% on held-out signers for 10–20 signs.
- Save the best checkpoint to `models/`.

### Phase 4: Real-time inference
- Sliding window over the live webcam stream; predict every N frames.
- Confidence threshold + "none" class + smoothing (same prediction K times in a row) to avoid flicker.
- Show the predicted word on screen and build up a word list.

### Phase 5: Words → written sentences
- PSL grammar differs from English and Urdu (signs come out as glosses: `ME WATER WANT`).
- v1: show the glosses as they are.
- v2: send the gloss sequence to an LLM to produce a proper sentence: "I want water." / "مجھے پانی چاہیے"
- Add fingerspelling (alphabet recognition from single-frame hand shapes) for names.

### Phase 6: App + scale
- Streamlit/Gradio demo → later web or mobile (export the model to ONNX / TFLite).
- Grow the vocabulary to 50 → 100 → 500 signs, and test with real Deaf users and PSL signers.
- Stretch goal: continuous signing without pauses (CTC loss, or a sequence-to-sequence model).

## Suggested folder layout
```
PSL-agent/
  data/raw/         recorded videos (optional)
  data/landmarks/   .npy keypoint sequences per sign
  src/collect.py    webcam recorder → landmarks
  src/dataset.py    loading, normalization, augmentation
  src/model.py      GRU / Transformer
  src/train.py
  src/live.py       real-time demo
  models/           checkpoints
  notebooks/        experiments
```

## Immediate next steps
1. Pick the first 10 signs and learn them correctly (from a PSL signer or the psl.org.pk videos).
2. Build `src/collect.py` (the recorder).
3. Record about 30 clips per sign → train the GRU baseline → live demo.
