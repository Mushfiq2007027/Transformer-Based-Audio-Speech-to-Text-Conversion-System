# 🎙️ Audio-Only Automatic Speech Recognition (AVSR) — Project Report

**Project Directory:** `d:\my_audio_avsr`
**Report Date:** March 24, 2026
**Status:** Learning/Exploratory (First ML Project)

---

## 1. Overview

This project is an **audio-only automatic speech recognition (ASR)** system trained and evaluated on the **LRS2 (Lip Reading Sentences 2)** dataset. It is based on the open-source [`deep_avsr`](https://github.com/smeetrs/deep_avsr) repository by **Smeet Shah (2020)** and was adapted for study and experimentation.

The goal is to transcribe spoken English audio clips into text at the **character level**, using a Transformer-based acoustic model combined with a character-level LSTM language model for beam search decoding.

---

## 2. Project Structure

```
my_audio_avsr/
│
├── config.py                  # Central configuration: paths, hyperparameters, char mappings
├── train.py                   # (Empty stub) Training entry point
├── inference.py               # (Empty stub) Inference entry point
├── requirements.txt           # Python dependencies
│
├── models/
│   ├── audio_net.py           # Main acoustic Transformer model (AudioNet)
│   └── lrs2_char_lm.py        # Character-level LSTM language model (LRS2CharLM)
│
├── data/
│   ├── lrs2_dataset.py        # Custom PyTorch Dataset classes for LRS2
│   └── utils.py               # Audio preprocessing and tensor preparation helpers
│
├── dataset/
│   ├── train.txt              # List of training sample paths (~48 KB)
│   ├── val.txt                # List of validation sample paths (~11 KB)
│   ├── train/                 # Training audio/transcript data
│   └── val/                   # Validation audio/transcript data
│
├── utils/
│   ├── decoders.py            # CTC greedy decode + beam search decode with LM
│   ├── general.py             # Train and evaluate loop functions
│   ├── metrics.py             # CER and WER computation
│   └── preprocessing.py       # (Minimal) preprocessing utilities
│
└── final/
    └── models/                # Pretrained and trained model checkpoints
```

> **Note:** `train.py` and `inference.py` are empty files — they were intended as entry-point scripts but were never implemented. The actual training/evaluation logic lives inside `utils/general.py`.

---

## 3. Dataset

| Property | Details |
|---|---|
| **Name** | LRS2 (Lip Reading Sentences 2) |
| **Type** | Audio + transcript pairs (`.wav` + `.txt`) |
| **Splits** | Pretrain, PreVal, Train, Val, Test |
| **Character Set** | A–Z (26), 0–9 (10), apostrophe (`'`), space (` `), `<EOS>` = **40 classes** |
| **Max transcript length** | 100 characters |
| **Train list size** | ~48 KB index file |
| **Val list size** | ~11 KB index file |

### Data Splits (Dataset Classes)
- **`LRS2Pretrain`** — handles the large pretrain + preval sets using curriculum learning (word-count limits per iteration).
- **`LRS2Main`** — handles the main train / val / test sets with minimum input-length enforcement.

Both classes apply optional **noise augmentation** at a configurable SNR (default 0 dB, with 5% probability).

---

## 4. Audio Preprocessing Pipeline

All audio samples go through the following steps:

1. **Read WAV file** using `scipy.io.wavfile`
2. **Pad** to ensure at least 4 STFT vectors can be produced
3. **Normalize** to unit max amplitude
4. **(Optional) Add noise** at a specified SNR in dB
5. **Normalize** to unit power
6. **Compute STFT** using `scipy.signal.stft`
   - Window: **Hamming**, 40 ms window, 30 ms overlap
   - Output: **321-dimensional** magnitude spectrum vectors at ~100 vectors/second
7. **Pad** the STFT output to make length a multiple of 4
8. **Convert** to PyTorch tensor

### STFT Parameters (from `config.py`)

| Parameter | Value |
|---|---|
| Window type | Hamming |
| Window length | 40 ms |
| Overlap | 30 ms |
| Feature dimension | 321 |

---

## 5. Model Architecture

### 5.1 Acoustic Model — `AudioNet`

An **audio-only Transformer-based ASR model**.

```
Input: [T × 321] STFT magnitude frames (T = time steps)
  │
  ▼
Conv1D (kernel=4, stride=4)  →  Downsample to [T/4 × 512] (25 vectors/sec)
  │
  ▼
Positional Encoding (sinusoidal, max_len=2500)
  │
  ▼
Transformer Encoder  (6 layers, 8 heads, FFN dim=2048, dropout=0.1)
  │
  ▼
Transformer Decoder  (6 layers, same config — used as a second encoder stack)
  │
  ▼
Conv1D (kernel=1)  →  Project to [T/4 × 40] logits
  │
  ▼
Log-Softmax  →  Output: log-probabilities over 40 character classes
```

| Hyperparameter | Value |
|---|---|
| Input feature size | 321 |
| Model dimension (`d_model`) | 512 |
| Attention heads | 8 |
| Encoder layers | 6 |
| Decoder layers | 6 (second encoder stack) |
| FFN hidden dim | 2048 |
| Dropout | 0.1 |
| Output classes | 40 |
| Max positional encoding length | 2500 |

### 5.2 Language Model — `LRS2CharLM`

A **character-level unidirectional LSTM language model**.

```
Input: character index
  │
  ▼
Embedding (38 vocab × 1024 dim)
  │
  ▼
LSTM (4 layers, 1024 hidden units, unidirectional)
  │
  ▼
Linear (1024 → 38)
  │
  ▼
Log-Softmax
```

| Hyperparameter | Value |
|---|---|
| Vocabulary size | 38 (A–Z, 0–9, `'`, space) |
| Embedding dim | 1024 |
| LSTM layers | 4 |
| LSTM hidden size | 1024 |
| Direction | Unidirectional |

> **Note:** The space character `' '` serves as the start-of-sequence token in the LM. The LM uses a slightly smaller character set (38) than the acoustic model (40), as it excludes `blank` and `<EOS>` tokens which are CTC-specific.

---

## 6. Training Strategy

### Curriculum Learning (Pretrain phase)
- Training starts with short transcripts of only **1 word** (`PRETRAIN_NUM_WORDS = 1`)
- The word limit is gradually increased over iterations
- This helps the model learn simpler mappings first before tackling full sentences

### Main Training
- Minimum input length of **145 STFT vectors** is enforced
- Step-based training (not epoch-based): 1 step = 16,384 samples
- Maximum 1000 steps with early stopping via WER plateau detection

### Training Parameters

| Parameter | Value |
|---|---|
| Batch size | 32 |
| Step size | 16,384 samples |
| Max steps | 1,000 |
| Random seed | 19220297 |
| Save frequency | every 10 steps |

### Optimizer & LR Scheduler

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Initial LR | 1e-4 |
| Final LR | 1e-6 |
| LR decay factor | 0.5 |
| LR patience | 15 steps (wait for WER plateau) |
| LR threshold | 0.001 (δ for plateau detection) |
| β₁ / β₂ | 0.9 / 0.999 |

### Loss Function
- **CTC (Connectionist Temporal Classification)** loss via `torch.nn.CTCLoss`
- Gradient flow is managed with `torch.backends.cudnn.flags(enabled=False)` for CTC compatibility

---

## 7. Decoding Methods

Two decoding schemes are implemented in `utils/decoders.py`:

### 7.1 CTC Greedy Decode
- Selects the **most probable character** at each time step
- `<EOS>` probabilities are merged into the blank token to prevent premature end-of-sentence predictions
- Standard CTC collapse (merge repeats, remove blanks) is applied
- Fast but less accurate

### 7.2 CTC Beam Search Decode (`ctc_search_decode`)
- Maintains a beam of width **100** candidate sequences
- **Shallow fusion** with the character LM:
  - LM score is weighted by `α = 0.5`
  - Length penalty exponent `β = 0.1`
- Tokens with probability below `1e-4` are pruned at each timestep
- LM state is carried forward for each beam entry (stateful LSTM inference)
- Produces significantly better results than greedy decode

| Parameter | Value |
|---|---|
| Beam width | 100 |
| LM weight α | 0.5 |
| Length penalty β | 0.1 |
| Threshold probability | 1e-4 |
| Use LM | True |

---

## 8. Evaluation Metrics

| Metric | Description |
|---|---|
| **CER** (Character Error Rate) | Edit distance at character level / total characters |
| **WER** (Word Error Rate) | Edit distance at word level / total words |

Both metrics use the `editdistance` library. The `<EOS>` token is excluded from both metrics before evaluation. Words are obtained by splitting predictions at the space character index.

---

## 9. Dependencies

```
torch
numpy
scipy
matplotlib
tqdm
librosa
```

*(Note: `editdistance` is used in `metrics.py` but is missing from `requirements.txt` — a minor oversight.)*

---

## 10. Observed Issues & Limitations (Being a First Project)

| Issue | Description |
|---|---|
| 🚫 Empty entry points | `train.py` and `inference.py` are empty stubs — the project was never unified into runnable scripts |
| 📦 Incomplete `requirements.txt` | `editdistance` dependency is used but not listed |
| ⚠️ Deprecated NumPy API | `np.float` is deprecated since NumPy 1.20 (used in `data/utils.py` line 122) — should be `float` |
| 🔁 Duplicated encoder architecture | The `audioDecoder` in `AudioNet` is actually another `TransformerEncoder` (not a true cross-attention decoder) — a conceptual naming issue in the original code |
| 📁 Google Colab paths in config | `config.py` contains hardcoded `/content/drive/MyDrive/` Colab paths, suggesting the original development was done in Google Colab |
| 🔗 Tight coupling | Config is a plain dictionary, making it harder to swap settings without modifying `config.py` directly |
| 🧪 No test script | There is no standalone test/evaluate script for final model evaluation |

---

## 11. Data Flow Summary

```
WAV file + TXT transcript
        │
        ▼
  STFT Preprocessing  (40ms window, 30ms overlap, Hamming)
        │
        ▼
  321-dim magnitude vectors  (padded to multiple of 4)
        │
        ▼
  AudioNet (Conv1D → Transformer Enc × 6 → Transformer Dec × 6 → Conv1D)
        │
        ▼
  Log-softmax over 40 characters  (CTC output)
        │
   ┌────┴────────────────────┐
   ▼                         ▼
Greedy Decode          Beam Search Decode
                      + LRS2CharLM (LSTM)
                        Shallow Fusion
        │
        ▼
  Predicted transcript string
        │
        ▼
  CER / WER evaluation
```

---

## 12. Credits & References

- **Original Repository:** [deep_avsr by Smeet Shah](https://github.com/smeetrs/deep_avsr)
- **Dataset:** LRS2 (Oxford Visual Geometry Group)
- **Key Papers:**
  - *Afouras et al., "Deep Audio-Visual Speech Recognition", 2018*
  - *Vaswani et al., "Attention Is All You Need", 2017* (Transformer)
  - *Graves et al., "Connectionist Temporal Classification", 2006* (CTC)

---

*This report was auto-generated by analyzing the codebase at `d:\my_audio_avsr`.*
