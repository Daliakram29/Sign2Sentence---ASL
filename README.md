# Sign2Sentence-ASL

**Recognizing American Sign Language signs and transforming them into English text and speech.**

Sign2Sentence-ASL is my Software Engineering graduation project. It explores how computer vision and deep learning can recognize **isolated American Sign Language (ASL) signs** from video and connect those predictions to English sentence generation and speech output.

The project combines landmark extraction, temporal sign recognition, a sentence-generation pipeline, and a web interface for working with recorded signing videos.

## What Sign2Sentence does

- **Processes signing videos** through an upload or recording workflow.
- **Extracts pose and hand landmarks** to represent the signer's movement across frames.
- **Recognizes signs** from a selected vocabulary using a temporal deep learning model.
- **Groups predicted signs** and uses them to produce readable English text.
- **Generates speech output** from the resulting text.

The current prototype focuses on a **150-sign vocabulary**. Recognition and sentence generation are separate stages: predicting an individual sign does not, by itself, establish that an entire ASL sentence has been translated correctly.

## How it works

**Video input → Landmark extraction → Temporal sign recognition → Sign segmentation → English text → Speech output**

### 1. Landmark extraction

MediaPipe extracts body and hand landmarks from video frames. The extracted coordinates are normalized to reduce differences caused by a signer's position and scale, then organized into sequences that describe movement over time.

### 2. Sign recognition

The recognizer is built in **PyTorch**, using convolutional layers to learn local movement patterns and a **bidirectional GRU** to model temporal information. The model predicts a sign label from the supported vocabulary.

### 3. Sentence and voice pipeline

The inference pipeline brings sign predictions together, identifies boundaries between signing segments, and produces an English sentence. A text-to-speech stage makes the sentence available as spoken output.

### 4. Web interface

The browser interface provides workflows for uploading or recording video and interacting with the recognition pipeline. It also presents the set of supported signs.

## Dataset and evaluation

The isolated-sign recognizer was developed using a selected vocabulary of **150 signs** from the **ASL Citizen** dataset. The training workflow includes landmark extraction, preprocessing, model training, and held-out evaluation.

**Reported isolated-sign test accuracy: 84.0% top-1.** This is a classification result for individual signs on the project's held-out test set. It is **not** an end-to-end sentence translation accuracy score.

The source videos are not distributed in this repository. Reproducing the experiment requires the corresponding dataset access, vocabulary mapping, data split, preprocessing configuration, model dependencies, and training settings.

## Technologies

**Python · PyTorch · MediaPipe · NumPy · CNN · Bi-GRU · Computer Vision · HTML · CSS · JavaScript**

## Project files

| File or directory | Purpose |
| --- | --- |
| `extract_landmarks.py` | Extracts and prepares landmarks from signing videos. |
| `train_v2.py` | Trains the sign-recognition model. |
| `recognizer_net.py` | Defines model components used by the recognizer. |
| `pipeline.py` | Connects recognition with the inference pipeline. |
| `sentence_and_voice.py` | Handles English text and speech output. |
| `api_server.py` | Provides backend endpoints for the web interface. |
| `eval_sentences.py`, `eval_my_clips.py` | Supports evaluation on sentence sequences and recorded clips. |
| `web/` | Browser interface. |
| `vocabulary/vocab_150.csv` | Selected 150-sign vocabulary and label mapping. |

## Current scope and next steps

Sign2Sentence-ASL is an **experimental prototype**. The current recognition model works with a defined set of isolated signs, while segmenting longer signing sequences and constructing sentences remain active areas of development.

The next areas of work are improving recognition across different signers and recording conditions, evaluating the complete inference pipeline, and making the segmentation and sentence output more reliable.

## Author

**Dalya Akram**  
[GitHub](https://github.com/Daliakram29) · [Portfolio](https://daliakram29.github.io/dalia-akram.github.io/)
