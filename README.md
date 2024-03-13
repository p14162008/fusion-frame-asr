# Fusion Frame ASR

A custom speech-recognition model trained from scratch on the [LibriSpeech](https://www.openslr.org/12) corpus, packaged for distributed training on **Google Cloud Vertex AI**.

The model is a hybrid **Conv1D → Bidirectional LSTM** classifier built in TensorFlow/Keras, with a full preprocessing pipeline (pre-emphasis filter, high-pass filter, percentile-based length normalization) and end-to-end support for Google Cloud Storage paths for both inputs and model artifacts.

## Architecture

```
Audio (16 kHz mono)
      │
      ▼
Pre-emphasis + high-pass filter (300 Hz Butterworth, order 10)
      │
      ▼
Pad/truncate to 95th-percentile length
      │
      ▼
Conv1D(64) → MaxPool → Conv1D(128) → MaxPool
      │
      ▼
BiLSTM(128, return_sequences) → BiLSTM(64)
      │
      ▼
Dense(256) → Dropout(0.3) → Dense(num_classes, softmax)
```

## Project layout

```
fusion-frame-backend/
├── trainer/
│   ├── __init__.py
│   └── task.py              # Vertex AI training entry point
├── fusion_frame_ai.py       # Standalone / local training script
├── setup.py                 # Packaging for Vertex AI
├── scripts/
│   └── download_librispeech.py
├── VERTEX_AI_INSTRUCTIONS.md
└── requirements.txt
```

## Quick start (local)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Download a LibriSpeech subset (~6 GB)
python scripts/download_librispeech.py --subset train-clean-100

# Train locally
python fusion_frame_ai.py \
  --job-dir=./output \
  --data-dir=./LibriSpeech \
  --epochs=10 \
  --batch-size=32
```

## Training on Vertex AI

Build the source distribution and submit a custom training job:

```bash
python setup.py sdist --formats=gztar
gsutil cp dist/fusion-frame-ai-0.1.tar.gz gs://<your-bucket>/fusion-frame-ai/

gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name="fusion-frame-training" \
  --python-package-uris=gs://<your-bucket>/fusion-frame-ai/fusion-frame-ai-0.1.tar.gz \
  --python-module=trainer.task \
  --container-image-uri=gcr.io/cloud-aiplatform/training/tf-gpu.2-17:latest \
  --args="--job-dir=gs://<your-bucket>/output","--use-direct-urls","--epochs=10","--batch-size=32" \
  --machine-type=n1-standard-4 \
  --accelerator-type=NVIDIA_TESLA_T4 \
  --accelerator-count=1
```

See [`VERTEX_AI_INSTRUCTIONS.md`](./VERTEX_AI_INSTRUCTIONS.md) for the full step-by-step walkthrough (console UI, hyperparameters, troubleshooting).

## GCS integration

Both `--data-dir` and `--job-dir` accept `gs://` paths. When a GCS path is detected, the script transparently:

- streams audio bytes through `google.cloud.storage` into an in-memory `librosa` decoder
- saves the trained Keras model and `LabelEncoder` back to the bucket

This makes it trivial to attach a Vertex AI training job to a bucket of audio and walk away.

## Requirements

- Python 3.8+
- TensorFlow ≥ 2.4 (tested up to 2.17)
- `librosa`, `scipy`, `numpy`, `scikit-learn`
- `google-cloud-storage` (optional, only for `gs://` paths)

## Status

This was built as a hands-on exercise in (1) building an ASR model from raw audio rather than fine-tuning a pretrained one and (2) packaging a TensorFlow project for cloud training. It is **not** a production-grade ASR system — for that use [Whisper](https://github.com/openai/whisper) or [wav2vec 2.0](https://huggingface.co/facebook/wav2vec2-large-960h). It is a complete, working training pipeline you can deploy to Vertex AI today.
