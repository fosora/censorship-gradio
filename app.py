from __future__ import annotations

import spaces

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
LABELS = [
    "FEMALE_GENITALIA_COVERED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_COVERED",
    "MALE_GENITALIA_EXPOSED",
]

_detector = None
_detector_provider = "not initialized"


def load_detector():
    """Initialize NudeNet and use ONNX Runtime CUDA when it is available."""
    global _detector, _detector_provider

    if _detector is None:
        # Import torch before ONNX Runtime so its CUDA/cuDNN libraries are
        # available to onnxruntime-gpu on Hugging Face GPU hardware.
        try:
            import torch  # noqa: F401
        except ImportError:
            pass

        import onnxruntime as ort
        import nudenet
        from nudenet import NudeDetector

        model_path = Path(nudenet.__file__).resolve().parent / "320n.onnx"
        available_providers = ort.get_available_providers()

        detector = NudeDetector()

        if "CUDAExecutionProvider" in available_providers:
            try:
                gpu_session = ort.InferenceSession(
                    str(model_path),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                active_providers = gpu_session.get_providers()
                if "CUDAExecutionProvider" not in active_providers:
                    raise RuntimeError(
                        "ONNX Runtime did not activate CUDAExecutionProvider."
                    )

                # NudeNet 3.4.2 creates its session with the default provider.
                # Replace it with the CUDA-enabled session while keeping its
                # own preprocessing and detection/postprocessing implementation.
                detector.onnx_session = gpu_session
                _detector_provider = ", ".join(active_providers)
            except Exception as gpu_error:
                _detector_provider = (
                    "CPUExecutionProvider "
                    f"(CUDA initialization failed: {type(gpu_error).__name__}: {gpu_error})"
                )
        else:
            _detector_provider = (
                "CPUExecutionProvider "
                "(CUDAExecutionProvider is not installed or available)"
            )

        _detector = detector

    return _detector


def normalize_box(box: Any, width: int, height: int):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    x, y, w, h = (int(round(float(value))) for value in box)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def pixelate_region(image: np.ndarray, bounds: tuple[int, int, int, int], block_size: int):
    x1, y1, x2, y2 = bounds
    region = image[y1:y2, x1:x2]
    if region.size == 0:
        return
    small_w = max(1, (x2 - x1) // block_size)
    small_h = max(1, (y2 - y1) // block_size)
    tiny = cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA)
    image[y1:y2, x1:x2] = cv2.resize(
        tiny, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST
    )


def draw_debug_image(original: Image.Image, detections: list[dict], threshold: float):
    preview = original.copy()
    draw = ImageDraw.Draw(preview)
    width, height = preview.size
    for item in detections:
        score = float(item.get("score", 0))
        if score < threshold:
            continue
        bounds = normalize_box(item.get("box"), width, height)
        if bounds is None:
            continue
        label = f"{item.get('class', 'unknown')} · {score:.2f}"
        draw.rectangle(bounds, outline="#ff3b30", width=max(2, width // 500))
        draw.text((bounds[0] + 3, max(0, bounds[1] - 16)), label, fill="#ff3b30")
    return preview


def process_one(
    file_path: str,
    detector: NudeDetector,
    selected_labels: list[str],
    confidence: float,
    pixel_size: int,
):
    path = Path(file_path)
    original = Image.open(path).convert("RGB")
    rgb = np.asarray(original)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]

    raw_detections = detector.detect(str(path))
    selected = [
        item for item in raw_detections
        if item.get("class") in selected_labels
        and float(item.get("score", 0)) >= confidence
    ]

    censored = bgr.copy()
    applied = []
    for item in selected:
        bounds = normalize_box(item.get("box"), width, height)
        if bounds is not None:
            pixelate_region(censored, bounds, pixel_size)
            applied.append(item)

    censored_image = Image.fromarray(cv2.cvtColor(censored, cv2.COLOR_BGR2RGB))
    debug_image = draw_debug_image(original, selected, confidence)
    report_detections = []
    for item in raw_detections:
        report_detections.append({
            "class": item.get("class"),
            "score": float(item.get("score", 0)),
            "box": [int(v) for v in item.get("box", [])],
            "selected": item in selected,
        })

    return {
        "name": path.name,
        "original": original,
        "censored": censored_image,
        "debug": debug_image,
        "detections": report_detections,
        "selected_count": len(applied),
        "raw_count": len(raw_detections),
        "status": "processed" if applied else "no matching detections",
    }


@spaces.GPU(duration=120)
def run_censorship(
    files,
    selected_labels,
    confidence,
    pixel_size,
    include_debug,
    progress=gr.Progress(),
):
    if not files:
        raise gr.Error("Upload at least one image.")
    if not selected_labels:
        raise gr.Error("Select at least one detection class.")

    detector = load_detector()
    results = []
    errors = []
    gallery = []
    report = []

    for index, file in enumerate(files):
        file_path = file if isinstance(file, str) else getattr(file, "name", None)
        if not file_path:
            continue
        filename = Path(file_path).name
        progress((index + 1) / len(files), desc=f"Processing {filename}")
        try:
            result = process_one(
                file_path, detector, selected_labels, confidence, int(pixel_size)
            )
            results.append(result)
            gallery.append((result["original"], f"{filename} — Original"))
            gallery.append((result["censored"], f"{filename} — Censored"))
            if include_debug:
                gallery.append((result["debug"], f"{filename} — Detection overlay"))
            report.append({
                "name": result["name"],
                "status": result["status"],
                "selected_detections": result["selected_count"],
                "detections": result["detections"],
            })
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    if not results:
        raise gr.Error("No images could be processed. " + " | ".join(errors))

    archive_path = None
    with tempfile.NamedTemporaryFile(suffix=".zip", prefix="censorship_", delete=False) as temp:
        archive_path = temp.name

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for result in results:
            stem = Path(result["name"]).stem
            archive.writestr(
                f"censored/{stem}_censored.png",
                image_bytes(result["censored"]),
            )
            if include_debug:
                archive.writestr(
                    f"debug/{stem}_debug.png",
                    image_bytes(result["debug"]),
                )
        archive.writestr("results.json", json.dumps(report, indent=2))

    summary = (
        f"Completed: {len(results)} image(s), "
        f"{sum(item['selected_count'] for item in results)} region(s) pixelated.\n\n"
        f"**Inference provider:** {_detector_provider}"
    )
    if errors:
        summary += "\n\nSome files could not be processed:\n" + "\n".join(errors)
    return gallery, summary, json.dumps(report, indent=2), archive_path


def image_bytes(image: Image.Image) -> bytes:
    import io
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


with gr.Blocks(title="Censorship — NSFW Image Censor", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🛡️ Censorship
        Automatically detect selected NudeNet classes and pixelate matching
        regions in your images.
        
        **Privacy:** files are processed by this Hugging Face Space. Temporary
        files and generated ZIP archives reside in its runtime environment.
        Do not upload sensitive images to a Space you do not trust.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            image_files = gr.File(
                label="Upload images",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )
            classes = gr.CheckboxGroup(
                choices=LABELS,
                value=LABELS,
                label="Detection classes",
            )
            confidence = gr.Slider(
                minimum=0, maximum=1, value=0.5, step=0.05,
                label="Minimum confidence",
            )
            pixel_size = gr.Slider(
                minimum=2, maximum=64, value=12, step=1,
                label="Pixelation strength (larger = coarser blocks)",
            )
            include_debug = gr.Checkbox(
                value=True, label="Include detection-overlay images in results and ZIP"
            )
            run_button = gr.Button("Run censorship", variant="primary")

        with gr.Column(scale=3):
            status = gr.Markdown("Upload images and configure the detection settings.")
            gallery = gr.Gallery(
                label="Image results",
                columns=2,
                height="auto",
                object_fit="contain",
                preview=True,
            )
            report_json = gr.Code(label="Detection report (JSON)", language="json")
            download = gr.File(label="Download all results (ZIP)")

    run_button.click(
        fn=run_censorship,
        inputs=[image_files, classes, confidence, pixel_size, include_debug],
        outputs=[gallery, status, report_json, download],
    )

    gr.Markdown(
        """
        ---
        Detection powered by [NudeNet](https://github.com/notAI-tech/NudeNet).
        Adapted from [fosora/censorship](https://github.com/fosora/censorship).
        """
    )


if __name__ == "__main__":
    demo.queue().launch()
