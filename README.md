# Sign2Sentence-ASL

**From isolated ASL signs to English sentences and speech.**

Sign2Sentence-ASL is an ongoing graduation project exploring video-based American Sign Language (ASL) recognition. It uses body and hand landmarks extracted from sign videos, a temporal deep learning classifier for a defined vocabulary, and a prototype pipeline to assemble recognized signs into English text and speech.

> **Status:** Research and development. This is a vocabulary-based prototype, **not** an accurate or general-purpose continuous ASL-to-English translator.

## Why this version exists

An earlier Sign2Sentence experiment used the **How2Sign** dataset to explore sentence-level translation directly from video. Generalization proved difficult, so this repository follows a more measurable, incremental approach: **isolated sign classification → sequence of predictions → sentence generation → speech**. Sentence-level recognition remains a future research direction.

## Pipeline

```text
Sign video / webcam
         ↓
Pose and hand landmark extraction (MediaPipe)
         ↓
Temporal feature sequences
         ↓
CNN + bidirectional GRU sign classifier
         ↓
Predicted sign labels and segmentation
         ↓
English sentence generation
         ↓
Speech output + web interface
```

## Current scope

- Defined vocabulary: approximately **150 signs** in the current experiment.
- Landmark-based temporal classification using PyTorch.
- Prototype inference API and web interface with upload/record workflows.
- Experimental segmentation, sentence formation, and audio output.
- Exploring live webcam integration and continuous-sign handling.

**Evaluation note:** The project's reported **84.0% top-1 test accuracy** is for a held-out **isolated-sign classification** test set. It is **not** end-to-end sentence translation accuracy. Add a reproducible evaluation protocol, split details, and confusion matrix to [`docs/results.md`](docs/results.md) before presenting it as independently verifiable.

## Technologies

Python · PyTorch · MediaPipe · NumPy · Computer Vision · CNN · Bi-GRU · Web frontend / API

## Repository contents

This starter contains documentation and repository setup files only. **Model training, inference, API, and web application source files must be copied from the working project and tested after reorganizing.** Do not treat the directory outline below as evidence that the code is included yet.

Suggested structure:

```text
src/data/         landmark extraction
src/models/       training and model definitions
src/inference/    prediction, segmentation, sentence and speech
src/api/          backend endpoints
web/              browser demo
assets/screenshots/   UI/demo media
 docs/            methodology, limitations, evaluation
```

## Reproducing the work

Reproduction instructions will be added when the project's exact dependencies, model artifacts, preprocessing parameters, vocabulary mapping, and training split are published. There is **no verified installation or one-command demo** in this starter repository.

## Data and attribution

The current isolated-sign work uses a selected ASL vocabulary and videos prepared for training. Document the exact dataset source(s), version(s), access links, licenses, and train/validation/test split in [`docs/methodology.md`](docs/methodology.md) before publishing a reproducibility claim. Do not upload dataset videos unless their licenses expressly permit redistribution.

The earlier sentence-level exploration used **How2Sign**; it is a separate experimental stage and is not the training pipeline described by this repository.

## Limitations and next steps

- Isolated-sign accuracy does not measure fluent ASL translation quality.
- Generalization to new signers, recording conditions, and continuous signing needs evaluation.
- Sentence generation may insert or infer words that were not explicitly recognized; results should be clearly labeled as generated.
- Future: improve validation, robustness, sign segmentation, and investigate sentence-level models again.

## Author

**Dalya Akram** · [GitHub](https://github.com/Daliakram29) · [Portfolio](https://daliakram29.github.io/dalia-akram.github.io/)
