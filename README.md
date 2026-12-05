---
title: Censorship
emoji: 🛡️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
---

# Censorship — Gradio

A Gradio application for Hugging Face Spaces, adapted from
[fosora/censorship](https://github.com/fosora/censorship).

Upload multiple images, detect selected NudeNet classes, pixelate detected
regions, inspect original/censored/debug previews, and download a ZIP archive
with the processed images and a JSON report.

## Features

- Batch image upload (JPG, JPEG, PNG, WEBP, BMP)
- NudeNet ONNX inference
- Selectable detection classes and confidence threshold
- Adjustable pixelation strength
- Original, censored, and detection-overlay previews
- JSON report with detection classes, scores, and bounding boxes
- Batch ZIP export

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Space and select **Gradio** as the SDK.
2. Choose CPU hardware to start (GPU is optional).
3. Push the files in this repository to the Space, or configure the Space to use this repository.
4. Hugging Face Spaces installs `requirements.txt` and launches `app.py`.

The first inference can take longer while NudeNet initializes and obtains its
default ONNX weights. The detector is reused for subsequent requests while the
Space process remains alive.

## Privacy and resource notes

Images are processed by the Space runtime. The app creates a temporary copy
for NudeNet inference and removes it after detection; the generated ZIP is kept
temporarily so it can be downloaded. A public Space is not a private service:
the Space owner controls the runtime. Large batches may exceed available CPU
memory or execution resources, so process them in smaller groups.

## Credits

- Original CLI and image-censoring logic: [fosora/censorship](https://github.com/fosora/censorship)
- Detection engine: [NudeNet](https://github.com/notAI-tech/NudeNet)
