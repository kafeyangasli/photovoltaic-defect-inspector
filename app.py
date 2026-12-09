import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from torch.nn import functional as F

from models import UNet


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
PMRNET_SOURCE = ROOT / "PMRNet" / "PMRNet.py"
RESULTS_DIR = ROOT / "results"
SAMPLES_DIR = ROOT / "samples"

MODEL_NAMES = {"UNet": "U-Net", "PMRNet": "PMRNet"}
IMAGE_TYPES = ("png", "jpg", "jpeg", "bmp", "tif", "tiff")
MATCH_COLOR = (105, 203, 178)
PREDICTION_COLOR = (247, 153, 119)
REFERENCE_COLOR = (130, 168, 246)
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
IMAGE_ERRORS = (OSError, ValueError, Image.DecompressionBombError)

PAGE_STYLE = """
<style>
.block-container {max-width: 1440px; padding-top: 3rem; padding-bottom: 3rem;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
.map-legend {display: flex; flex-wrap: wrap; gap: .25rem 1rem; font-size: .875rem;}
.map-legend span {display: inline-flex; align-items: center; gap: .5rem;}
.map-legend i {width: .75rem; height: .75rem; border-radius: .25rem;}
@media (max-width: 640px) {
    .block-container {padding-top: 2.5rem; padding-bottom: 2rem;}
}
</style>
"""


def read_config():
    path = RESULTS_DIR / "inference_config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    size = tuple(map(int, config.get("input_size", [320, 320])))
    if (
        len(size) != 2
        or min(size) <= 0
        or config.get("channels", 1) != 1
        or config.get("normalization", "divide_by_255") != "divide_by_255"
    ):
        raise ValueError("Expected a positive grayscale input size and divide_by_255 normalization.")
    thresholds = config.get("thresholds", {})
    path = RESULTS_DIR / "thresholds.json"
    if not thresholds and path.is_file():
        thresholds = json.loads(path.read_text(encoding="utf-8"))
    thresholds = {name: float(value) for name, value in thresholds.items() if name in MODEL_NAMES}
    for name, value in thresholds.items():
        if not 0 <= value <= 1:
            raise ValueError(f"The {MODEL_NAMES[name]} threshold must be between 0 and 1.")
    return size, thresholds


@st.cache_resource(max_entries=4)
def load_model(name, checkpoint, checkpoint_revision, device):
    # The checkpoint revision keys the cache so replacing a file reloads its weights.
    if name == "UNet":
        model = UNet()
    else:
        from PMRNet.PMRNet import PMRNet

        model = PMRNet(in_channels=1, num_classes=1)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    return model, sum(parameter.numel() for parameter in model.parameters())


@st.cache_data(show_spinner=False, max_entries=12)
def decode_grayscale(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        return np.array(image.convert("L"))


@st.cache_data(show_spinner=False, max_entries=6)
def prepare_input(image_bytes, size):
    image = decode_grayscale(image_bytes)
    resized = Image.fromarray(image).resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255, image.shape


@st.cache_data(show_spinner=False, max_entries=12)
def infer(name, checkpoint, checkpoint_revision, image_bytes, size, device):
    model, parameters = load_model(name, checkpoint, checkpoint_revision, device)
    normalized, original_shape = prepare_input(image_bytes, size)
    x = torch.from_numpy(normalized)[None, None].to(device)
    with torch.inference_mode():
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000
        probability = F.interpolate(
            logits.float().sigmoid(), size=original_shape, mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
    return probability, latency_ms, parameters


def png(image):
    data = io.BytesIO()
    Image.fromarray(image).save(data, format="PNG")
    return data.getvalue()


def overlay(image, mask, color=PREDICTION_COLOR):
    rgb = np.repeat(image[..., None], 3, axis=2)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * np.asarray(color)
    return rgb


def difference_map(image, first, second):
    rgb = np.repeat(image[..., None], 3, axis=2) // 2
    rgb[first & second] = MATCH_COLOR
    rgb[first & ~second] = PREDICTION_COLOR
    rgb[~first & second] = REFERENCE_COLOR
    return rgb


def map_legend(match, first_only, second_only):
    items = []
    for text, (r, g, b) in zip(
        (match, first_only, second_only), (MATCH_COLOR, PREDICTION_COLOR, REFERENCE_COLOR)
    ):
        items.append(f'<span><i aria-hidden="true" style="background:#{r:02x}{g:02x}{b:02x}"></i>{text}</span>')
    st.html('<div class="map-legend">' + "".join(items) + "</div>")


def metrics(prediction, reference):
    tp = int((prediction & reference).sum())
    fp = int((prediction & ~reference).sum())
    fn = int((~prediction & reference).sum())
    pred_edge = prediction & ~binary_erosion(prediction)
    ref_edge = reference & ~binary_erosion(reference)
    boundary_precision = 0
    boundary_recall = 0
    if ref_edge.any():
        boundary_precision = (pred_edge & (distance_transform_edt(~ref_edge) <= 2)).sum() / max(pred_edge.sum(), 1)
    if pred_edge.any():
        boundary_recall = (ref_edge & (distance_transform_edt(~pred_edge) <= 2)).sum() / max(ref_edge.sum(), 1)
    return {
        "Dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "IoU": tp / max(tp + fp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "Boundary F1": 2 * boundary_precision * boundary_recall / max(boundary_precision + boundary_recall, 1e-12),
    }


def render_settings(size, thresholds):
    st.header("Inspection settings")
    checkpoints = {}
    for name, display_name in MODEL_NAMES.items():
        path = MODEL_DIR / f"{name}.pt"
        if not path.is_file():
            st.warning(f"{display_name} unavailable. {path.name} is missing from models/.")
        elif name == "PMRNet" and not PMRNET_SOURCE.is_file():
            st.warning("PMRNet source is missing. Follow the PMRNet setup step in README.md.")
        else:
            checkpoints[name] = path

    available = list(checkpoints)
    selected = st.multiselect("Models", available, default=available, format_func=MODEL_NAMES.get)
    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    device = st.selectbox("Device", devices, format_func=str.upper)
    cutoffs = {}
    for name in selected:
        threshold = thresholds.get(name, 0.5)
        cutoffs[name] = st.slider(
            f"{MODEL_NAMES[name]} threshold", 0.0, 1.0, threshold, 0.01,
            key=f"threshold_{name}_{threshold}",
        )
        if name not in thresholds:
            st.caption("Using the uncalibrated threshold of 0.50")
    st.caption(f"Model input · {size[1]} × {size[0]} px · grayscale")
    return {name: checkpoints[name] for name in selected}, cutoffs, device


def render_input():
    st.subheader("Image input")
    with st.container(border=True):
        left, right = st.columns(2)
        uploaded = left.file_uploader("EL image", type=IMAGE_TYPES, key="el_image")
        reference = right.file_uploader(
            "Reference mask (optional)", type=IMAGE_TYPES, key="reference_mask",
            help="Upload a mask with the same pixel dimensions as the EL image to calculate metrics.",
        )
        sample = None
        if uploaded is None:
            labels = SAMPLES_DIR / "labels"
            samples = sorted(image.name for image in (SAMPLES_DIR / "images").glob("*.png") if (labels / image.name).is_file())
            if samples:
                sample = st.selectbox(
                    "Try a bundled sample", samples, index=None,
                    placeholder="Choose an EL image and its reference mask", key="bundled_sample",
                )
    return uploaded, reference, sample


def render_prediction(name, image, truth, probability, mask, latency_ms):
    st.subheader(MODEL_NAMES[name])
    defect_pixels = int(mask.sum())
    regions = label(mask, structure=EIGHT_CONNECTED)[1]
    left, right = st.columns(2)
    left.metric("Defect pixels", f"{defect_pixels:,}")
    right.metric("Defect area", f"{defect_pixels / mask.size:.4%}")
    left.metric("Connected regions", regions, help="Groups of adjacent predicted pixels")
    right.metric("Forward pass", f"{latency_ms:.1f} ms")

    mask_image = mask.astype(np.uint8) * 255
    defect_overlay = overlay(image, mask)
    st.image(defect_overlay, caption="Defect overlay", width="stretch", output_format="PNG")
    mask_action, overlay_action = st.columns(2)
    mask_action.download_button(
        "Download mask", png(mask_image), f"{name}_mask.png", "image/png",
        key=f"{name}_mask", on_click="ignore", width="stretch",
    )
    overlay_action.download_button(
        "Download overlay", png(defect_overlay), f"{name}_overlay.png", "image/png",
        key=f"{name}_overlay", on_click="ignore", width="stretch",
    )

    details = st.expander("Prediction details", key=f"{name}_details", on_change="rerun")
    if details.open:
        with details:
            mask_view, probability_view = st.columns(2)
            mask_view.image(mask_image, caption="Binary mask", width="stretch", output_format="PNG")
            probability_view.image((probability * 255).astype(np.uint8), caption="Probability map", width="stretch")
            if truth is not None:
                st.image(difference_map(image, mask, truth), caption="Reference comparison", width="stretch", output_format="PNG")
                map_legend("Correct detection", "False positive", "False negative")
    return defect_pixels


def render_inspection(uploaded, reference, sample, checkpoints, cutoffs, size, device):
    if uploaded is None and sample is None:
        return

    image_name = uploaded.name if uploaded is not None else sample
    try:
        image_bytes = uploaded.getvalue() if uploaded is not None else (SAMPLES_DIR / "images" / sample).read_bytes()
        image = decode_grayscale(image_bytes)
    except IMAGE_ERRORS as error:
        st.error(f"Could not read the EL image. {error}")
        return

    truth = None
    try:
        if uploaded is None:
            reference_bytes = (SAMPLES_DIR / "labels" / sample).read_bytes()
        else:
            reference_bytes = reference.getvalue() if reference is not None else None
        if reference_bytes is not None:
            mask = decode_grayscale(reference_bytes) > 0
            if mask.shape == image.shape:
                truth = mask
            else:
                st.error(
                    f"The reference mask is {mask.shape[1]} × {mask.shape[0]} px. "
                    f"Upload a {image.shape[1]} × {image.shape[0]} px mask to calculate metrics."
                )
    except IMAGE_ERRORS as error:
        st.error(f"Could not read the reference mask. {error}")

    st.subheader("Source preview")
    st.caption(f"{image_name} · {image.shape[1]} × {image.shape[0]} px")
    original, reference_preview = st.columns(2)
    original.image(image, caption="Original EL image", width="stretch")
    if truth is not None:
        reference_preview.image(
            overlay(image, truth, MATCH_COLOR), caption="Reference mask overlay",
            width="stretch", output_format="PNG",
        )

    if not checkpoints:
        st.info("Select a model in Inspection settings to run segmentation.")
        return

    st.subheader("Segmentation results")
    rows = []
    masks = {}
    for (name, path), column in zip(checkpoints.items(), st.columns(len(checkpoints))):
        with column, st.container(border=True):
            try:
                metadata = path.stat()
                revision = (metadata.st_mtime_ns, metadata.st_size)
                with st.spinner(f"Running {MODEL_NAMES[name]}…"):
                    probability, latency_ms, parameters = infer(name, path, revision, image_bytes, size, device)
            except Exception as error:
                st.error(f"{MODEL_NAMES[name]} could not run. {error}")
                continue
            prediction = probability >= cutoffs[name]
            masks[name] = prediction
            defect_pixels = render_prediction(name, image, truth, probability, prediction, latency_ms)
            row = {
                "Model": name, "Parameters": parameters, "Threshold": cutoffs[name],
                "Latency (ms)": latency_ms, "Defect pixels": defect_pixels,
            }
            if truth is not None:
                row.update(metrics(prediction, truth))
            rows.append(row)

    if len(masks) == 2:
        st.subheader("Model agreement")
        st.image(difference_map(image, masks["UNet"], masks["PMRNet"]), width=448, output_format="PNG")
        map_legend("Both models", "U-Net only", "PMRNet only")

    if rows:
        st.subheader("Quantitative comparison")
        comparison = pd.DataFrame(rows)
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.download_button(
            "Download comparison CSV", comparison.to_csv(index=False), "comparison.csv",
            "text/csv", on_click="ignore", width="content",
        )
        st.caption("Latency measures one forward pass after model loading and preprocessing")


def render_report():
    st.subheader("Experiment overview")
    st.caption("Saved test-set metrics, training curves, and benchmarks")
    if not RESULTS_DIR.is_dir():
        st.info("Extract experiment_results.zip into the results folder to view the report.")
        return
    tables = [
        ("overall_extended.csv", "Extended test metrics"),
        ("overall.csv", "Overall test metrics"),
        ("by_size.csv", "Metrics by defect size"),
        ("efficiency.csv", "Benchmark"),
    ]
    for filename, title in tables:
        path = RESULTS_DIR / filename
        if path.is_file():
            st.subheader(title)
            table = pd.read_csv(path).rename(columns={"Unnamed: 0": "model"})
            st.dataframe(table, hide_index=True, width="stretch")

    for name, display_name in MODEL_NAMES.items():
        path = RESULTS_DIR / f"{name}_history.csv"
        if path.is_file():
            st.subheader(f"{display_name} training")
            data = pd.read_csv(path).rename(columns={"train_loss": "Training", "val_loss": "Validation"})
            loss, dice = st.columns(2)
            loss.line_chart(data, x="epoch", y=["Training", "Validation"], x_label="Epoch", y_label="Loss")
            dice.line_chart(data, x="epoch", y="val_dice", x_label="Epoch", y_label="Validation Dice")

    figures = sorted((RESULTS_DIR / "figures").glob("*.png"))
    if figures:
        gallery = st.expander("Experiment figures", key="experiment_figures", on_change="rerun")
        if gallery.open:
            with gallery:
                for path in figures:
                    st.image(str(path), caption=path.stem.replace("_", " ").capitalize(), width="content")


def main():
    st.set_page_config(page_title="Photovoltaic Defect Inspector", layout="wide")
    st.html(PAGE_STYLE)
    st.title("Photovoltaic Defect Inspector")
    st.caption("Segmentasi microdefect photovoltaic cell berbasis Deep Learning menggunakan UNet dan PMRNet.")

    inspection, report = st.tabs(
        ["Microdefect Analysis", "Experiment Results"], key="app_view", on_change="rerun",
    )
    try:
        size, thresholds = read_config()
    except (OSError, ValueError, TypeError, AttributeError) as error:
        inspection.error(f"Invalid inference configuration. {error}")
    else:
        with st.sidebar:
            checkpoints, cutoffs, device = render_settings(size, thresholds)
        with inspection:
            uploaded, reference, sample = render_input()
            if inspection.open:
                render_inspection(uploaded, reference, sample, checkpoints, cutoffs, size, device)

    if report.open:
        with report:
            render_report()


if __name__ == "__main__":
    main()
