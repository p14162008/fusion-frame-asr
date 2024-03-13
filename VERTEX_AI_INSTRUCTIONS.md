# Fusion Frame AI - Vertex AI Training Instructions

This document provides step-by-step instructions for packaging your Fusion Frame AI training application and running it on Google Cloud Vertex AI.

## Prerequisites

Before you begin, make sure you have:

1. A Google Cloud Platform (GCP) account with billing enabled
2. Google Cloud SDK (gcloud) installed and configured
3. A Google Cloud Storage bucket created in your project
4. Python 3.7+ installed on your local machine

## Step 1: Prepare Your Training Application

Your training application has already been structured correctly with:
- `setup.py` - Package configuration and dependencies
- `trainer/` directory - Contains your training code
- `trainer/__init__.py` - Makes trainer a proper Python package
- `trainer/task.py` - Your main training code

## Step 2: Create a Source Distribution Package

1. Open a command prompt or terminal
2. Navigate to your project directory (where setup.py is located)
3. Run the following command to create a source distribution:

```
python setup.py sdist --formats=gztar
```

This will create a `.tar.gz` file in the `dist/` directory, for example: `dist/fusion-frame-ai-0.1.tar.gz`

## Step 3: Upload the Package to Google Cloud Storage

1. Create a Cloud Storage bucket if you don't already have one:

```
gsutil mb -l us-central1 gs://your-bucket-name
```

2. Upload your distribution package to the bucket:

```
gsutil cp dist/fusion-frame-ai-0.1.tar.gz gs://your-bucket-name/fusion-frame-ai/
```

## Step 4: Create and Run a Vertex AI Training Job

### Using Google Cloud Console

1. Go to the [Vertex AI section](https://console.cloud.google.com/vertex-ai) in the Google Cloud Console
2. Navigate to "Training" in the left sidebar
3. Click "Create" to create a new training job
4. Select "Custom training (advanced)" option
5. Fill in the basic details:
   - Name: Give your training job a name
   - Region: Select a region (e.g., us-central1)
6. In the "Model details" section:
   - Select "No managed model" if you're just training
   - Or configure model details if you want Vertex AI to manage your model
   - For "Model output directory" field (if shown), enter: `gs://your-bucket-name/fusion-frame-ai/output`
     - This is where Vertex AI will store your model artifacts
     - This should match the `--job-dir` parameter you'll specify later
7. In the "Training container" section:
   - Select "Custom container"
   - Choose "Pre-built container"
   - Select a TensorFlow container (e.g., "TensorFlow 2.17" - the latest available)
     - Note: Any TensorFlow version from 2.4.0 to 2.17 will work with this code
   - In "Python package" section:
     - Package location: `gs://your-bucket-name/fusion-frame-ai/fusion-frame-ai-0.1.tar.gz`
     - Python module: `trainer.task`
8. In the "Hyperparameters" section:
   - Add the following arguments:
     - `--job-dir`: `gs://your-bucket-name/fusion-frame-ai/output`
     - `--use-direct-urls`: (no value needed, just the flag)
     - `--epochs`: `10` (or your preferred number)
     - `--batch-size`: `32` (or your preferred number)
9. In the "Compute and pricing" section:
   - Select your machine type (e.g., n1-standard-4)
   - Select accelerator type if needed (e.g., NVIDIA Tesla T4)
10. Review and create the training job

### Using gcloud Command Line

Alternatively, you can create and run the training job using the gcloud command:

```
gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name="fusion-frame-training" \
  --python-package-uris=gs://your-bucket-name/fusion-frame-ai/fusion-frame-ai-0.1.tar.gz \
  --python-module=trainer.task \
  --container-image-uri=gcr.io/cloud-aiplatform/training/tf-cpu.2-17:latest \
  --args="--job-dir=gs://your-bucket-name/fusion-frame-ai/output","--use-direct-urls","--epochs=10","--batch-size=32" \
  --machine-type=n1-standard-4
```

> **Note:** The `--job-dir` parameter specifies where your model artifacts will be stored. This is equivalent to the "Model output directory" field in the Google Cloud Console.

## Step 5: Monitor Your Training Job

1. In the Google Cloud Console, go to Vertex AI > Training
2. Click on your training job to view details
3. You can see logs, metrics, and the status of your job

## Step 6: Access Your Trained Model

After training completes successfully:

1. Your model will be saved to the specified `--job-dir` location
2. You can find the model at: `gs://your-bucket-name/fusion-frame-ai/output/fusion_frame_model`
3. The encoder will be at: `gs://your-bucket-name/fusion-frame-ai/output/fusion_frame_encoder.pkl`

## Using Your Model

To use your trained model:

1. Download the model and encoder from Google Cloud Storage:
```
gsutil -m cp -r gs://your-bucket-name/fusion-frame-ai/output/fusion_frame_model ./
gsutil cp gs://your-bucket-name/fusion-frame-ai/output/fusion_frame_encoder.pkl ./
```

2. Load and use the model in your application:
```python
from fusion_frame_ai import FusionFrameAI

# Initialize the model
fusion_ai = FusionFrameAI()

# Load the trained model and encoder
fusion_ai.load_model(
    model_path="./fusion_frame_model",
    encoder_path="./fusion_frame_encoder.pkl"
)

# Use the model for transcription
transcript = fusion_ai.transcribe("path/to/audio.flac")
print(transcript)
```

## TensorFlow Container Versions

Vertex AI provides several pre-built TensorFlow container versions. For this project:

- **Recommended**: TensorFlow 2.17 (latest available)
  - Container URI: `gcr.io/cloud-aiplatform/training/tf-cpu.2-17:latest` (CPU only)
  - Container URI: `gcr.io/cloud-aiplatform/training/tf-gpu.2-17:latest` (with GPU support)

- **Minimum Required**: TensorFlow 2.4.0 (as specified in setup.py)
  - Container URI: `gcr.io/cloud-aiplatform/training/tf-cpu.2-4:latest` (CPU only)
  - Container URI: `gcr.io/cloud-aiplatform/training/tf-gpu.2-4:latest` (with GPU support)

- **Other Options**: Any TensorFlow version between 2.4.0 and 2.17 will work
  - For example: 2.8, 2.11, 2.15, etc.
  - Format: `gcr.io/cloud-aiplatform/training/tf-[cpu/gpu].[version]:latest`

Choose the latest version (2.17) for the best performance and feature set, unless you have specific reasons to use an older version.

## Troubleshooting

### Common Issues

1. **Missing dependencies**: If you encounter dependency errors, make sure all required packages are listed in setup.py.

2. **Permission errors**: Ensure your Google Cloud account has the necessary permissions to create and run Vertex AI jobs.

3. **Storage errors**: Make sure your Cloud Storage bucket exists and is accessible.

4. **Out of memory errors**: If your job fails due to memory issues, try using a machine type with more memory or reduce your batch size.

### Getting Help

If you encounter issues not covered here:

1. Check the Vertex AI logs for detailed error messages
2. Refer to the [Vertex AI documentation](https://cloud.google.com/vertex-ai/docs)
3. Search for similar issues on Stack Overflow or Google Cloud community forums

## Additional Resources

- [Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)
- [Custom Training with Python Package](https://cloud.google.com/vertex-ai/docs/training/create-custom-job)
- [Google Cloud Storage Documentation](https://cloud.google.com/storage/docs)
