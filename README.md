---
title: Censorship
emoji: 🛡️
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# Censorship — NSFW Image Censor

A Streamlit application for Hugging Face Spaces, adapted from
[fosora/censorship](https://github.com/fosora/censorship).

Upload one or more images, detect selected NudeNet classes, pixelate detected
regions, inspect a detection overlay, and download individual PNGs or a ZIP
containing the batch results and a JSON report.

## Features

- Batch image upload (JPG, JPEG, PNG, WEBP, BMP)
- NudeNet ONNX inference
- Selectable detection classes and confidence threshold
- Adjustable pixelation strength
- Original / censored comparison and detection-overlay preview
- Individual PNG downloads and batch ZIP export
- JSON report with detection classes, scores, and bounding boxes

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Space and select **Streamlit** as the SDK.
2. Set the hardware to CPU (GPU is optional).
3. Upload or push the files from this repository.
4. Hugging Face Spaces installs `requirements.txt` and starts `app.py`.

The first inference may take longer while NudeNet initializes/downloads its
default ONNX weights. The model is cached for the lifetime of the Space process.

## Privacy and resource notes

Uploaded images are handled in the running Space container and temporary files
are removed after inference. Do not assume a public Space is a private service:
the Space owner controls the runtime. The Space has finite memory, CPU, storage,
and execution time; process large batches in smaller groups.

## Credits

- Original CLI and image-censoring logic: [fosora/censorship](https://github.com/fosora/censorship)
- Detection engine: [NudeNet](https://github.com/notAI-tech/NudeNet)

This project is licensed under the MIT License, consistent with the original
repository.
