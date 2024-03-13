"""
Fusion Frame AI - Speech Recognition Training Script for Google Cloud Vertex AI

This script trains a speech recognition model using TensorFlow and can be used
as a training script for Google Cloud Vertex AI custom training jobs.

Requirements:
- tensorflow>=2.4.0
- librosa>=0.8.0
- scipy>=1.6.0
- numpy>=1.19.0
- scikit-learn>=0.24.0
- google-cloud-storage>=1.42.0

Example usage:
python fusion_frame_ai.py --job-dir=gs://your-bucket/output --data-dir=gs://your-bucket/data --epochs=10 --batch-size=32
"""

import numpy as np
import tensorflow as tf
import librosa
import scipy.signal
import os
import argparse
import pickle
import sys
import tempfile
import tarfile
import urllib.request
import shutil
from sklearn.preprocessing import LabelEncoder


class FusionFrameAI:
    def __init__(self, max_audio_length=None):
        self.max_audio_length = max_audio_length
        self.model = None  # Will be created after we know the input shape

    def create_neural_net(self, input_shape, num_classes):
        """Create a neural network for speech recognition with appropriate input and output shapes"""
        model = tf.keras.Sequential([
            tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Conv1D(128, kernel_size=3, activation='relu'),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True)),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation='softmax')  # Proper output for classification
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model

    def preprocess_audio(self, file_path):
        """Preprocess a single audio file from local path or GCS"""
        print(f"🔍 Loading audio: {file_path}")
        try:
            # Handle Google Cloud Storage paths
            if file_path.startswith("gs://"):
                try:
                    from google.cloud import storage
                    import io

                    # Parse the GCS path
                    bucket_name = file_path.split("/")[2]
                    blob_name = "/".join(file_path.split("/")[3:])

                    # Initialize GCS client
                    storage_client = storage.Client()
                    bucket = storage_client.get_bucket(bucket_name)
                    blob = bucket.blob(blob_name)

                    # Download to memory
                    audio_bytes = blob.download_as_bytes()
                    audio_io = io.BytesIO(audio_bytes)

                    # Load with librosa
                    y, sr = librosa.load(audio_io, sr=16000, dtype=np.float32)
                except ImportError:
                    print("⚠️ google-cloud-storage package not installed. Cannot access GCS paths.")
                    return None
                except Exception as e:
                    print(f"❌ Error accessing GCS file {file_path}: {str(e)}")
                    return None
            else:
                # Local file path
                y, sr = librosa.load(file_path, sr=16000, dtype=np.float32)

            print(f"✅ Original audio shape: {y.shape}")

            # Apply pre-emphasis filter
            y = librosa.effects.preemphasis(y)

            # Pad or truncate to max_length if specified
            if self.max_audio_length:
                if len(y) < self.max_audio_length:
                    y = np.pad(y, (0, self.max_audio_length - len(y)), mode="constant")
                elif len(y) > self.max_audio_length:
                    y = y[:self.max_audio_length]

            # Apply high-pass filter
            filtered_audio = scipy.signal.sosfilt(
                scipy.signal.butter(10, 300, 'hp', fs=sr, output='sos'), y
            )

            print(f"✅ Final processed shape: {filtered_audio.shape}")
            return np.expand_dims(filtered_audio, axis=-1)
        except Exception as e:
            print(f"❌ Error processing audio {file_path}: {str(e)}")
            return None

    def load_transcript(self, transcript_path):
        """Load and process a transcript file"""
        print(f"🔍 Loading transcript: {transcript_path}")
        try:
            with open(transcript_path, 'r', encoding="utf-8") as file:
                transcript = file.read().strip()

            print(f"✅ Loaded transcript: {transcript[:100]}...")
            return transcript
        except Exception as e:
            print(f"❌ Error loading transcript {transcript_path}: {str(e)}")
            return None

    def train(self, audio_files, transcripts, epochs=5, batch_size=5, validation_split=0.2):
        """Train the model on the provided audio files and transcripts"""
        print("🚀 Starting training process...")

        # Process all audio files
        processed_audio = []
        valid_transcripts = []

        # First pass to determine max length if not specified
        if not self.max_audio_length:
            print("📏 Calculating maximum audio length...")
            lengths = []
            for audio_path in audio_files[:min(100, len(audio_files))]:  # Sample a subset for efficiency
                try:
                    y, _ = librosa.load(audio_path, sr=16000, dtype=np.float32)
                    lengths.append(len(y))
                except Exception as e:
                    print(f"⚠️ Warning: Could not load {audio_path} for length calculation: {str(e)}")

            if lengths:
                # Use 95th percentile to avoid outliers making the model too large
                self.max_audio_length = int(np.percentile(lengths, 95))
                print(f"📏 Set maximum audio length to {self.max_audio_length} samples")
            else:
                self.max_audio_length = 160000  # Default to 10 seconds at 16kHz
                print(f"📏 Using default maximum audio length of {self.max_audio_length} samples")

        # Process audio files
        for i, (audio_path, transcript) in enumerate(zip(audio_files, transcripts)):
            if i % 10 == 0:
                print(f"🔄 Processing file {i+1}/{len(audio_files)}")

            processed = self.preprocess_audio(audio_path)
            if processed is not None:
                processed_audio.append(processed)
                valid_transcripts.append(transcript)

        if not processed_audio:
            raise ValueError("❌ No valid audio files were processed. Cannot train the model.")

        # Convert to numpy arrays
        X = np.array(processed_audio)

        # Encode the transcripts
        encoder = LabelEncoder()
        y = encoder.fit_transform(valid_transcripts)

        # Save the encoder for later use
        self.encoder = encoder

        # Create the model with the appropriate input shape
        input_shape = X[0].shape
        num_classes = len(encoder.classes_)
        print(f"🧠 Creating neural network with input shape {input_shape} and {num_classes} output classes")
        self.model = self.create_neural_net(input_shape, num_classes)

        # Train the model
        print(f"🏋️ Training model with {len(X)} samples for {epochs} epochs")
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )

        print("✅ Training complete!")
        return history

    def save_model(self, model_path="fusion_frame_model", encoder_path="fusion_frame_encoder.pkl"):
        """Save the trained model and encoder to disk or Google Cloud Storage"""
        import pickle

        if self.model is None:
            raise ValueError("❌ No model to save. Please train the model first.")

        # Handle Google Cloud Storage paths for model
        if model_path.startswith("gs://"):
            print(f"💾 Saving model to GCS: {model_path}")
            # Save model to a temporary local directory first
            import tempfile
            import shutil

            temp_model_dir = tempfile.mkdtemp()
            try:
                local_model_path = os.path.join(temp_model_dir, "model")
                self.model.save(local_model_path)

                # Upload to GCS
                try:
                    from google.cloud import storage

                    # Parse the GCS path
                    bucket_name = model_path.split("/")[2]
                    model_prefix = "/".join(model_path.split("/")[3:])

                    # Initialize GCS client
                    storage_client = storage.Client()
                    bucket = storage_client.get_bucket(bucket_name)

                    # Upload all files in the saved model directory
                    for root, dirs, files in os.walk(local_model_path):
                        for file in files:
                            local_file_path = os.path.join(root, file)
                            relative_path = os.path.relpath(local_file_path, temp_model_dir)
                            gcs_path = os.path.join(model_prefix, relative_path)
                            blob = bucket.blob(gcs_path)
                            blob.upload_from_filename(local_file_path)
                            print(f"  ✓ Uploaded {local_file_path} to gs://{bucket_name}/{gcs_path}")

                except ImportError:
                    print("⚠️ google-cloud-storage package not installed. Cannot save to GCS.")
                    raise
                except Exception as e:
                    print(f"❌ Error saving model to GCS: {str(e)}")
                    raise
            finally:
                # Clean up temporary directory
                shutil.rmtree(temp_model_dir)
        else:
            # Local file path
            if not os.path.exists(os.path.dirname(model_path)) and os.path.dirname(model_path):
                os.makedirs(os.path.dirname(model_path))

            print(f"💾 Saving model to local path: {model_path}")
            self.model.save(model_path)

        # Handle encoder saving
        if hasattr(self, 'encoder') and self.encoder is not None:
            # Handle Google Cloud Storage paths for encoder
            if encoder_path.startswith("gs://"):
                print(f"💾 Saving encoder to GCS: {encoder_path}")
                try:
                    from google.cloud import storage
                    import io

                    # Serialize encoder to bytes
                    encoder_bytes = io.BytesIO()
                    pickle.dump(self.encoder, encoder_bytes)
                    encoder_bytes.seek(0)

                    # Parse the GCS path
                    bucket_name = encoder_path.split("/")[2]
                    blob_name = "/".join(encoder_path.split("/")[3:])

                    # Initialize GCS client
                    storage_client = storage.Client()
                    bucket = storage_client.get_bucket(bucket_name)
                    blob = bucket.blob(blob_name)

                    # Upload to GCS
                    blob.upload_from_file(encoder_bytes)

                except ImportError:
                    print("⚠️ google-cloud-storage package not installed. Cannot save to GCS.")
                    raise
                except Exception as e:
                    print(f"❌ Error saving encoder to GCS: {str(e)}")
                    raise
            else:
                # Local file path
                if not os.path.exists(os.path.dirname(encoder_path)) and os.path.dirname(encoder_path):
                    os.makedirs(os.path.dirname(encoder_path))

                print(f"💾 Saving encoder to local path: {encoder_path}")
                with open(encoder_path, 'wb') as f:
                    pickle.dump(self.encoder, f)

        print("✅ Model and encoder saved successfully!")

    def load_model(self, model_path="fusion_frame_model", encoder_path="fusion_frame_encoder.pkl"):
        """Load a trained model and encoder from disk or Google Cloud Storage"""
        import pickle

        # Handle Google Cloud Storage paths for model
        if model_path.startswith("gs://"):
            print(f"📂 Loading model from GCS: {model_path}")
            try:
                # TensorFlow can load models directly from GCS paths
                self.model = tf.keras.models.load_model(model_path)
            except Exception as e:
                print(f"❌ Error loading model from GCS: {str(e)}")
                raise
        else:
            # Local file path
            if not os.path.exists(model_path):
                raise ValueError(f"❌ Model path {model_path} does not exist.")

            print(f"📂 Loading model from local path: {model_path}")
            self.model = tf.keras.models.load_model(model_path)

        # Handle Google Cloud Storage paths for encoder
        if encoder_path.startswith("gs://"):
            print(f"📂 Loading encoder from GCS: {encoder_path}")
            try:
                from google.cloud import storage
                import io

                # Parse the GCS path
                bucket_name = encoder_path.split("/")[2]
                blob_name = "/".join(encoder_path.split("/")[3:])

                # Initialize GCS client
                storage_client = storage.Client()
                bucket = storage_client.get_bucket(bucket_name)
                blob = bucket.blob(blob_name)

                # Check if blob exists
                if not blob.exists():
                    print(f"⚠️ Warning: Encoder file {encoder_path} not found in GCS.")
                    return

                # Download to memory
                encoder_bytes = io.BytesIO()
                blob.download_to_file(encoder_bytes)
                encoder_bytes.seek(0)

                # Deserialize
                self.encoder = pickle.load(encoder_bytes)

            except ImportError:
                print("⚠️ google-cloud-storage package not installed. Cannot load from GCS.")
                return
            except Exception as e:
                print(f"⚠️ Warning: Error loading encoder from GCS: {str(e)}")
                return
        else:
            # Local file path
            if os.path.exists(encoder_path):
                print(f"📂 Loading encoder from local path: {encoder_path}")
                with open(encoder_path, 'rb') as f:
                    self.encoder = pickle.load(f)
            else:
                print(f"⚠️ Warning: Encoder file {encoder_path} not found.")

        print("✅ Model loaded successfully!")

    def transcribe(self, audio_path):
        """Transcribe an audio file using the trained model"""
        if self.model is None:
            raise ValueError("❌ No model available. Please train or load a model first.")

        if not hasattr(self, 'encoder') or self.encoder is None:
            raise ValueError("❌ No encoder available. Cannot convert predictions to text.")

        # Preprocess the audio
        processed_audio = self.preprocess_audio(audio_path)
        if processed_audio is None:
            raise ValueError(f"❌ Failed to process audio file {audio_path}")

        # Make prediction
        processed_audio = np.expand_dims(processed_audio, axis=0)  # Add batch dimension
        prediction = self.model.predict(processed_audio)

        # Get the predicted class
        predicted_class = np.argmax(prediction, axis=1)[0]

        # Convert back to text
        transcript = self.encoder.inverse_transform([predicted_class])[0]

        return transcript


def get_all_audio_transcripts(base_path):
    """Load all audio files and their transcripts from the given directory or GCS path"""
    data = []
    audio_files = []
    transcripts = []

    # Check if this is a Google Cloud Storage path
    if base_path.startswith("gs://"):
        try:
            from google.cloud import storage
            print(f"🔍 Accessing Google Cloud Storage path: {base_path}")

            # Parse the GCS path
            bucket_name = base_path.split("/")[2]
            prefix = "/".join(base_path.split("/")[3:])

            # Initialize GCS client
            storage_client = storage.Client()
            bucket = storage_client.get_bucket(bucket_name)

            # Get all blobs with the given prefix
            blobs = list(bucket.list_blobs(prefix=prefix))

            # Find transcript files
            transcript_blobs = [blob for blob in blobs if blob.name.endswith(".txt")]

            for transcript_blob in transcript_blobs:
                try:
                    # Download transcript content
                    transcript_content = transcript_blob.download_as_string().decode("utf-8")
                    transcript_dict = {line.split()[0]: " ".join(line.split()[1:]) 
                                      for line in transcript_content.splitlines() if line.strip()}

                    # Get the directory of the transcript file
                    transcript_dir = os.path.dirname(transcript_blob.name)

                    # Find audio files in the same directory
                    audio_blobs = [blob for blob in blobs if blob.name.startswith(transcript_dir) and blob.name.endswith(".flac")]

                    for audio_blob in audio_blobs:
                        file_name = os.path.basename(audio_blob.name)
                        file_id = file_name.replace(".flac", "")
                        transcript = transcript_dict.get(file_id)
                        if transcript:
                            # Use the full GCS path for the audio file
                            audio_path = f"gs://{bucket_name}/{audio_blob.name}"
                            audio_files.append(audio_path)
                            transcripts.append(transcript)

                except Exception as e:
                    print(f"❌ Error processing transcript blob {transcript_blob.name}: {str(e)}")

        except ImportError:
            print("⚠️ google-cloud-storage package not installed. Cannot access GCS paths.")
            return audio_files, transcripts
        except Exception as e:
            print(f"❌ Error accessing GCS path {base_path}: {str(e)}")
            return audio_files, transcripts
    else:
        # Local file system path
        if not os.path.exists(base_path):
            print(f"⚠️ Warning: Path {base_path} does not exist. Skipping.")
            return audio_files, transcripts

        print(f"🔍 Searching for audio files in local path: {base_path}")

        for root, dirs, files in os.walk(base_path):
            transcript_file = next((f for f in files if f.endswith(".txt")), None)
            if transcript_file:
                try:
                    with open(os.path.join(root, transcript_file), 'r', encoding="utf-8") as file:
                        transcript_dict = {line.split()[0]: " ".join(line.split()[1:]) 
                                          for line in file.readlines() if line.strip()}

                    for file_name in files:
                        if file_name.endswith(".flac"):
                            file_path = os.path.join(root, file_name)
                            file_id = file_name.replace(".flac", "")
                            transcript = transcript_dict.get(file_id)
                            if transcript:
                                audio_files.append(file_path)
                                transcripts.append(transcript)
                except Exception as e:
                    print(f"❌ Error processing transcript file {os.path.join(root, transcript_file)}: {str(e)}")

    print(f"✅ Found {len(audio_files)} audio files with transcripts in {base_path}")
    return audio_files, transcripts


def download_and_extract_datasets(temp_dir=None):
    """Download and extract LibriSpeech datasets from OpenSLR URLs

    Args:
        temp_dir: Optional temporary directory to use. If None, a new one will be created.

    Returns:
        Path to the directory containing the extracted datasets
    """
    # URLs for the LibriSpeech datasets
    dataset_urls = [
        "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
        "https://www.openslr.org/resources/12/train-other-500.tar.gz"
    ]

    # Create a temporary directory if none is provided
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp()
        print(f"📂 Created temporary directory: {temp_dir}")

    # Directory to extract the datasets to
    extract_dir = os.path.join(temp_dir, "LibriSpeech")
    os.makedirs(extract_dir, exist_ok=True)

    # Download and extract each dataset
    for url in dataset_urls:
        dataset_name = url.split("/")[-1]
        download_path = os.path.join(temp_dir, dataset_name)

        print(f"⬇️ Downloading {dataset_name} from {url}...")
        try:
            # Download the dataset
            urllib.request.urlretrieve(url, download_path)
            print(f"✅ Downloaded {dataset_name} to {download_path}")

            # Extract the dataset
            print(f"📦 Extracting {dataset_name}...")
            with tarfile.open(download_path, "r:gz") as tar:
                tar.extractall(path=extract_dir)
            print(f"✅ Extracted {dataset_name} to {extract_dir}")

            # Remove the downloaded tar.gz file to save space
            os.remove(download_path)
            print(f"🗑️ Removed {download_path}")
        except Exception as e:
            print(f"❌ Error processing {dataset_name}: {str(e)}")

    # Return the path to the extracted data
    return os.path.join(extract_dir, "LibriSpeech")

def main():
    """Main function for Google Cloud Vertex AI training"""
    parser = argparse.ArgumentParser(description="Fusion Frame AI - Speech Recognition Training for Vertex AI")

    # Standard Vertex AI arguments
    parser.add_argument('--job-dir', type=str, required=False, default='./model_output',
                        help='GCS location to write checkpoints and export models (defaults to ./model_output when running locally)')
    parser.add_argument('--data-dir', type=str, required=False,
                        help='GCS or local path to training data')
    parser.add_argument('--use-direct-urls', action='store_true',
                        help='Download datasets directly from OpenSLR URLs')

    # Model training parameters
    parser.add_argument('--epochs', type=int, default=5, 
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=5, 
                        help='Batch size for training')
    parser.add_argument('--validation-split', type=float, default=0.2,
                        help='Fraction of data to use for validation')
    parser.add_argument('--max-audio-length', type=int, default=None,
                        help='Maximum audio length in samples (default: auto-detect)')

    args = parser.parse_args()

    # Check if we're running in Vertex AI
    is_vertex_ai = os.environ.get('AIP_MODE') == 'TRAIN'

    if is_vertex_ai:
        print(f"🚀 Starting Fusion Frame AI training on Vertex AI")
    else:
        print(f"🚀 Starting Fusion Frame AI training in local environment")

    print(f"💾 Output directory: {args.job_dir}")
    print(f"⚙️ Training with {args.epochs} epochs and batch size {args.batch_size}")

    # Create the output directory if it doesn't exist and it's a local path
    if not args.job_dir.startswith("gs://") and not os.path.exists(args.job_dir):
        print(f"📁 Creating local output directory: {args.job_dir}")
        os.makedirs(args.job_dir, exist_ok=True)

    # Initialize the AI model
    fusion_ai = FusionFrameAI(max_audio_length=args.max_audio_length)

    # Get all audio files and transcripts from the data directory
    all_audio_files = []
    all_transcripts = []

    # Determine if we should use direct URLs
    use_direct_urls = args.use_direct_urls or not args.data_dir

    # Variable to track if we need to clean up a temporary directory
    temp_dir = None

    if use_direct_urls or is_vertex_ai:
        print("🌐 Using direct URLs to download LibriSpeech datasets")
        # Create a temporary directory for the datasets
        temp_dir = tempfile.mkdtemp()
        try:
            # Download and extract the datasets
            data_dir = download_and_extract_datasets(temp_dir)
            print(f"📂 Using downloaded data from: {data_dir}")

            # Load dataset from the downloaded directory
            audio_files, transcripts = get_all_audio_transcripts(data_dir)
            all_audio_files.extend(audio_files)
            all_transcripts.extend(transcripts)
        except Exception as e:
            print(f"❌ Error downloading datasets: {str(e)}")
            if args.data_dir:
                print(f"⚠️ Falling back to provided data directory: {args.data_dir}")
                audio_files, transcripts = get_all_audio_transcripts(args.data_dir)
                all_audio_files.extend(audio_files)
                all_transcripts.extend(transcripts)
    elif args.data_dir:
        print(f"📂 Using provided data directory: {args.data_dir}")
        # Load dataset from the provided directory
        audio_files, transcripts = get_all_audio_transcripts(args.data_dir)
        all_audio_files.extend(audio_files)
        all_transcripts.extend(transcripts)
    else:
        print("❌ No data source specified. Please provide --data-dir or use --use-direct-urls")
        return 1

    if not all_audio_files:
        print("❌ No audio files found. Please check the dataset path.")
        return 1

    print(f"✅ Loaded {len(all_audio_files)} audio files for training.")

    # Train the model
    fusion_ai.train(
        all_audio_files, 
        all_transcripts, 
        epochs=args.epochs, 
        batch_size=args.batch_size,
        validation_split=args.validation_split
    )

    print("✅ AI Training Complete! 🎉")

    # Prepare paths for model artifacts
    model_path = os.path.join(args.job_dir, "fusion_frame_model")
    encoder_path = os.path.join(args.job_dir, "fusion_frame_encoder.pkl")

    # Save the model
    fusion_ai.save_model(model_path, encoder_path)
    print(f"✅ Model saved to {model_path}")
    print(f"✅ Encoder saved to {encoder_path}")

    # Clean up temporary directory if one was created
    if temp_dir and os.path.exists(temp_dir):
        print(f"🧹 Cleaning up temporary directory: {temp_dir}")
        try:
            shutil.rmtree(temp_dir)
            print(f"✅ Removed temporary directory: {temp_dir}")
        except Exception as e:
            print(f"⚠️ Warning: Could not remove temporary directory {temp_dir}: {str(e)}")

    return 0


# Interactive mode removed for Vertex AI compatibility


if __name__ == "__main__":
    # Execute the main function for Vertex AI training
    sys.exit(main())
