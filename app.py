from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from nudenet import NudeDetector


st.set_page_config(
    page_title="Censorship · NSFW Image Censor",
    page_icon="🛡️",
    layout="wide",
)

LABELS = [
    "FEMALE_GENITALIA_COVERED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_COVERED",
    "MALE_GENITALIA_EXPOSED",
]


@st.cache_resource(show_spinner="Loading NudeNet model…")
def load_detector() -> NudeDetector:
    """Load the default NudeNet ONNX detector once per Space process."""
    return NudeDetector()


def decode_image(data: bytes) -> tuple[np.ndarray, Image.Image]:
    pil_image = Image.open(io.BytesIO(data)).convert("RGB")
    rgb = np.asarray(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), pil_image


def normalize_box(box: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    x, y, w, h = (int(round(float(value))) for value in box)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def pixelate_region(image: np.ndarray, bounds: tuple[int, int, int, int], block_size: int) -> None:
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


def draw_debug_image(
    original: Image.Image, detections: list[dict[str, Any]], min_confidence: float
) -> Image.Image:
    preview = original.copy()
    draw = ImageDraw.Draw(preview)
    width, height = preview.size
    for item in detections:
        score = float(item.get("score", 0))
        if score < min_confidence:
            continue
        bounds = normalize_box(item.get("box"), width, height)
        if bounds is None:
            continue
        label = f"{item.get('class', 'unknown')} · {score:.2f}"
        draw.rectangle(bounds, outline="#ff3b30", width=max(2, width // 500))
        draw.text((bounds[0] + 3, max(0, bounds[1] - 16)), label, fill="#ff3b30")
    return preview


def process_image(
    uploaded_file,
    detector: NudeDetector,
    selected_labels: list[str],
    min_confidence: float,
    pixel_size: int,
    force_process: bool,
) -> dict[str, Any]:
    raw = uploaded_file.getvalue()
    original_bgr, original_pil = decode_image(raw)
    height, width = original_bgr.shape[:2]

    # NudeNet accepts a filesystem path. Use a temporary file and always clean it up.
    import os
    import tempfile

    suffix = os.path.splitext(uploaded_file.name)[1] or ".png"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(raw)
            temp_path = temp.name
        raw_detections = detector.detect(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

    detections = [
        item for item in raw_detections
        if item.get("class") in selected_labels
        and float(item.get("score", 0)) >= min_confidence
    ]

    censored_bgr = original_bgr.copy()
    applied = 0
    for item in detections:
        bounds = normalize_box(item.get("box"), width, height)
        if bounds is not None:
            pixelate_region(censored_bgr, bounds, pixel_size)
            applied += 1

    if force_process and applied == 0:
        # Force-process mirrors the CLI's option: emit an output even with no detections.
        pass

    censored_rgb = cv2.cvtColor(censored_bgr, cv2.COLOR_BGR2RGB)
    censored_pil = Image.fromarray(censored_rgb)
    debug_pil = draw_debug_image(original_pil, raw_detections, min_confidence)

    serializable = []
    for item in raw_detections:
        serializable.append({
            "class": item.get("class"),
            "score": float(item.get("score", 0)),
            "box": [int(v) for v in item.get("box", [])],
            "selected": item in detections,
        })

    return {
        "name": uploaded_file.name,
        "original": original_pil,
        "censored": censored_pil,
        "debug": debug_pil,
        "detections": serializable,
        "selected_count": applied,
        "raw_count": len(raw_detections),
        "status": "processed" if applied or force_process else "no matching detections",
    }


def image_to_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    output = io.BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def build_archive(results: list[dict[str, Any]], include_debug: bool) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        report = []
        for index, result in enumerate(results, start=1):
            safe_name = result["name"].replace("/", "_").replace("\\", "_")
            stem = safe_name.rsplit(".", 1)[0]
            archive.writestr(
                f"censored/{stem}_censored.png",
                image_to_bytes(result["censored"]),
            )
            if include_debug:
                archive.writestr(
                    f"debug/{stem}_debug.png",
                    image_to_bytes(result["debug"]),
                )
            report.append({
                "name": result["name"],
                "status": result["status"],
                "selected_detections": result["selected_count"],
                "all_detections": result["detections"],
            })
        archive.writestr("results.json", json.dumps(report, indent=2))
    output.seek(0)
    return output.getvalue()


st.title("🛡️ Censorship")
st.caption("Automatically detect selected NSFW regions and censor them with pixelation.")
st.info(
    "Images are processed in this Space session. They are not added to the repository. "
    "Avoid uploading sensitive images if you do not trust the Space operator."
)

with st.sidebar:
    st.header("Detection settings")
    selected_labels = st.multiselect(
        "Detection classes",
        LABELS,
        default=LABELS,
        help="Only the selected NudeNet classes will be pixelated.",
    )
    confidence = st.slider("Minimum confidence", 0.0, 1.0, 0.5, 0.05)
    pixel_size = st.slider(
        "Pixelation strength", min_value=2, max_value=64, value=12,
        help="Higher values create larger pixel blocks.",
    )
    include_debug = st.checkbox("Include detection-overlay images in ZIP", value=True)
    force_process = st.checkbox(
        "Always export an output, even with no matching detections", value=True
    )

uploaded_files = st.file_uploader(
    "Upload one or more images",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
)

if uploaded_files:
    st.write(f"**{len(uploaded_files)} image(s) ready**")
    if st.button("Run censorship", type="primary", use_container_width=True):
        if not selected_labels:
            st.error("Select at least one detection class.")
        else:
            try:
                detector = load_detector()
                progress = st.progress(0, text="Starting…")
                results = []
                status_area = st.empty()
                for index, uploaded in enumerate(uploaded_files):
                    status_area.write(f"Processing **{uploaded.name}**…")
                    try:
                        result = process_image(
                            uploaded, detector, selected_labels, confidence,
                            pixel_size, force_process
                        )
                        results.append(result)
                    except Exception as exc:
                        st.error(f"Could not process {uploaded.name}: {exc}")
                    progress.progress(
                        (index + 1) / len(uploaded_files),
                        text=f"Processed {index + 1} of {len(uploaded_files)}",
                    )
                status_area.empty()
                st.session_state["censorship_results"] = results
                st.session_state["censorship_debug"] = include_debug
                if results:
                    st.success(f"Finished processing {len(results)} image(s).")
            except Exception as exc:
                st.exception(exc)

results = st.session_state.get("censorship_results", [])
if results:
    st.divider()
    st.header("Results")
    st.caption("Compare the original image with its censored version.")
    for result in results:
        with st.expander(
            f"{result['name']} · {result['selected_count']} region(s) censored",
            expanded=True,
        ):
            left, right = st.columns(2)
            with left:
                st.image(result["original"], caption="Original", use_container_width=True)
            with right:
                st.image(result["censored"], caption="Censored", use_container_width=True)
            if st.session_state.get("censorship_debug", True):
                st.image(result["debug"], caption="Detection overlay", use_container_width=True)
            st.caption(
                f"Status: {result['status']} · "
                f"{result['raw_count']} total detection(s) from NudeNet"
            )
            st.download_button(
                "Download censored PNG",
                data=image_to_bytes(result["censored"]),
                file_name=f"{result['name'].rsplit('.', 1)[0]}_censored.png",
                mime="image/png",
                key=f"download_{result['name']}",
            )
    st.download_button(
        "Download all results (ZIP)",
        data=build_archive(results, st.session_state.get("censorship_debug", True)),
        file_name="censorship_results.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True,
    )
