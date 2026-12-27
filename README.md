# Sign2Sentence — ASL Recognition

Sign2Sentence is a deep learning-based web application that recognizes American Sign Language (ASL) signs and converts them into English sentences and speech.

The project combines computer vision, deep learning and natural language processing to support communication between sign language users and non-signers.

[🌐 Try the Live Demo](https://sign2sentence-asl-production.up.railway.app)

![Sign2Sentence Homepage](assets/homepage..jpg) 

## Overview

The system uses MediaPipe to extract hand and upper-body landmarks from video frames. These landmarks are processed by a deep learning model to recognize individual signs based on their movements and positions.

The application supports 150 ASL signs, allowing users to upload videos or record themselves signing directly through their camera.

## Features

- Live sign recognition during video recording
- Video upload and translation
- English sentence generation
- Text-to-speech conversion
- Synchronized video captions
- Manual correction of recognized signs
- Interactive practice mode
- Downloadable captioned videos

## Application Preview

### Practice Signs

Users can explore a selection of 15 practice signs, view demonstration videos and check the recognition performance of each sign.

<img src="assets/practice-mode.jpg" alt="Practice Signs" width="350">

### Camera Recording

Users can record themselves signing directly through their camera. The interface provides positioning guidelines to help users keep their hands and upper body visible during recording.

![Camera Recording](assets/camera-setup.png)

### Live Recognition

Recognized signs appear progressively as the user signs. Users can choose to hear each recognized word individually or listen to the complete sentence after recording.

![Live Recognition](assets/live-recognition.jpg)

### Translation Results

The recognized signs are combined into an English sentence. Users can review the detected signs, correct individual predictions, listen to the generated speech and replay the video with synchronized captions.

![Translation Results](assets/translation-results.jpg)

## How It Works

```mermaid
flowchart TD
    A[Video Input] --> B[MediaPipe Landmark Extraction]
    B --> C[Feature Engineering and Normalization]
    C --> D[Temporal Resampling]
    D --> E[1D-CNN]
    E --> F[Bidirectional GRU]
    F --> G[Temporal Pooling]
    G --> H[Sign Classification]
    H --> I[English Sentence Generation]
    I --> J[Text-to-Speech]
```

## Model Architecture

The recognition model combines a one-dimensional Convolutional Neural Network (1D-CNN) with a Bidirectional Gated Recurrent Unit (BiGRU).

The convolutional layers extract local movement patterns, while the BiGRU learns temporal relationships between video frames in both directions. Temporal pooling is then applied to produce a fixed-length representation for sign classification.

The final recognition system uses an ensemble of five trained models to generate predictions.

## Dataset

The model was trained and evaluated using a selected subset of the [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) dataset, which contains isolated American Sign Language signs performed by different signers under varying recording conditions.

## Model Performance

| Metric | Result |
|---|---:|
| Supported ASL signs | 150 |
| Test videos | 2,030 |
| Top-1 accuracy | 86.8% |
| Average per-sign accuracy | 86.5% |
| Ensemble size | 5 models |

These results represent isolated sign recognition performance on the held-out test set. End-to-end sentence translation accuracy has not yet been formally evaluated.

## Technologies

| Category | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Deep Learning | PyTorch |
| Computer Vision | MediaPipe, OpenCV |
| Data Processing | NumPy, Pandas |
| Backend | FastAPI, WebSockets |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker, Railway |

## Limitations

- Recognition is currently limited to 150 ASL signs.
- Users need to pause briefly between consecutive signs.
- Visually similar signs may be misclassified.
- Recognition performance depends on lighting, camera positioning and hand visibility.
- Sentence generation currently supports simple grammatical structures.
- Facial expressions and other non-manual features are not yet included in the recognition model.

## Future Improvements

- Expand the supported ASL vocabulary.
- Implement continuous sign language recognition.
- Incorporate facial expressions and non-manual features.
- Improve sentence generation using context-aware language models.
- Evaluate end-to-end translation performance.
- Improve recognition across different signing environments.

## Author

**Dalya Akram**

Software Engineering 

[GitHub](https://github.com/Daliakram29) · [Portfolio](https://daliakram29.github.io/dalia-akram.github.io/)
