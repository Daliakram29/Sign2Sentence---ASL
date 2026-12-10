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

**Evaluation note:** The project's reported **84.0% top-1 test accuracy** is for a held-out **isolated-sign classification** test set. It is **not** end-to-end sentence translation accuracy. 

## Technologies

Python · PyTorch · MediaPipe · NumPy · Computer Vision · CNN · Bi-GRU · Web frontend / API


## Limitations and next steps

- Isolated-sign accuracy does not measure fluent ASL translation quality.
- Generalization to new signers, recording conditions, and continuous signing needs evaluation.
- Sentence generation may insert or infer words that were not explicitly recognized; results should be clearly labeled as generated.
- Future: improve validation, robustness, sign segmentation, and investigate sentence-level models again.

## Author

**Dalya Akram** · [GitHub](https://github.com/Daliakram29) · [Portfolio](https://daliakram29.github.io/dalia-akram.github.io/)
