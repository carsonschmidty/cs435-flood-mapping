"""Streamlit viewer for Bolivia satellite imagery and flood prediction overlays.

The side-by-side view shows the radar image, the selected overlay and the hand
labels next to each other; switch it off in the sidebar to see one large image.

    streamlit run scripts/visualization/app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from floodmap.dashboard_data import (
    blend_overlay, load_chip_rasters, load_prediction_map, load_s2_true_color, read_chip_index, render_s1,
)

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("FLOODMAP_DASHBOARD_DATA", REPO / "data" / "floodmap-dashboard" / "bolivia"))
OPTICAL_BASE = "Sentinel-2 true color"
MODEL_DIRS = {
    "XGBoost": DATA_DIR / "predictions" / "xgboost",
    "U-Net": DATA_DIR / "predictions" / "unet_s2index_weak1008",
    "U-Net (hand-only)": DATA_DIR / "predictions" / "unet",
}
COLORS = {
    "Otsu baseline": (0, 213, 255),
    "XGBoost": (255, 92, 75),
    "U-Net": (75, 235, 137),
    "U-Net (hand-only)": (75, 235, 137),
    "Hand labels": (255, 65, 217),
    "Permanent water": (72, 131, 255),
}


@st.cache_data(show_spinner=False)
def cached_chip_index(data_dir: str) -> list[dict[str, str]]:
    return read_chip_index(Path(data_dir))


@st.cache_data(show_spinner=False)
def cached_chip_rasters(data_dir: str, chip_id: str) -> dict[str, np.ndarray]:
    return load_chip_rasters(Path(data_dir), chip_id)


@st.cache_data(show_spinner=False)
def cached_optical_image(data_dir: str, chip_id: str) -> tuple[np.ndarray, np.ndarray]:
    return load_s2_true_color(Path(data_dir), chip_id)


@st.cache_data(show_spinner="Loading chip predictions...")
def cached_prediction_map(
    prediction_dir: str, chip_id: str, shape: tuple[int, int], radar_valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return load_prediction_map(Path(prediction_dir), chip_id, shape, radar_valid)


def binary_metrics(predicted: np.ndarray, reference: np.ndarray, valid: np.ndarray) -> tuple[float, float, float]:
    scored = valid & (reference >= 0) & (predicted >= 0)
    if not scored.any():
        return float("nan"), float("nan"), float("nan")
    pred = predicted[scored] == 1
    truth = reference[scored] == 1
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    iou_denominator = tp + fp + fn
    precision_denominator = tp + fp
    recall_denominator = tp + fn
    iou = tp / iou_denominator if iou_denominator else float("nan")
    precision = tp / precision_denominator if precision_denominator else float("nan")
    recall = tp / recall_denominator if recall_denominator else float("nan")
    return iou, precision, recall


def format_metric(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.3f}"


def main() -> None:
    st.set_page_config(page_title="Bolivia Flood Map", page_icon="🌊", layout="wide")
    st.title("Bolivia flood mapping")
    st.caption("Satellite imagery with selectable baseline, model, and reference overlays.")

    try:
        chips = cached_chip_index(str(DATA_DIR))
    except (OSError, ValueError) as exc:
        st.error(f"Could not load Bolivia chip metadata from {DATA_DIR}: {exc}")
        st.info("Stage the Bolivia rasters first; see docs/VISUALIZATION.md.")
        st.stop()

    model_choices = [
        name for name, path in MODEL_DIRS.items()
        if path.is_dir() and any(path.rglob("*.parquet"))
    ]
    with st.sidebar:
        st.header("Map layers")
        selected_chip = st.selectbox(
            "Bolivia chip",
            chips,
            format_func=lambda chip: f"{chip['chip_id']} · {chip['date']}",
        )
        chip_id = selected_chip["chip_id"]
        has_optical = (DATA_DIR / "S2Hand" / f"{chip_id}_S2Hand.tif").is_file()
        base_choices = ["VV", "VH", "S1 composite"]
        if has_optical:
            base_choices.append(OPTICAL_BASE)
        base_band = st.selectbox("Base image", base_choices)
        overlays = ["None", "Otsu baseline", *model_choices, "Hand labels", "Permanent water"]
        overlay_name = st.selectbox("Overlay", overlays)
        overlay_opacity = st.slider("Overlay opacity", min_value=0.1, max_value=1.0, value=0.65, step=0.05)
        prediction_view = "Predicted water"
        if overlay_name in model_choices:
            prediction_view = st.radio("Model display", ["Predicted water", "Water probability"])
        remove_permanent = st.checkbox("Exclude permanent water from flood overlays", value=True)
        side_by_side = st.checkbox("Side by side: base image, overlay, hand labels", value=True)

    try:
        rasters = cached_chip_rasters(str(DATA_DIR), chip_id)
        shape = rasters["radar_valid"].shape
        base_valid = rasters["radar_valid"]
        if base_band == OPTICAL_BASE:
            image, base_valid = cached_optical_image(str(DATA_DIR), chip_id)
        else:
            image = render_s1(rasters["s1"], base_valid, base_band)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load aligned rasters for {chip_id}: {exc}")
        st.stop()

    reference = rasters["hand"]
    permanent = rasters["jrc"] == 1
    display_mask = rasters["radar_valid"] & base_valid
    if remove_permanent and overlay_name in (*model_choices, "Otsu baseline"):
        display_mask &= ~permanent

    prediction = None
    predicted = None
    overlay_mask = np.zeros(shape, dtype=bool)
    overlay_strength = np.zeros(shape, dtype=np.float32)
    if overlay_name == "Otsu baseline":
        predicted = rasters["otsu"].astype(np.int8)
        overlay_mask = (predicted == 1) & display_mask
        overlay_strength = overlay_mask.astype(np.float32)
    elif overlay_name in model_choices:
        try:
            probability, predicted = cached_prediction_map(
                str(MODEL_DIRS[overlay_name]), chip_id, shape, rasters["radar_valid"]
            )
        except (OSError, ValueError) as exc:
            st.error(f"Could not load {overlay_name} predictions: {exc}")
            st.stop()
        prediction = probability
        if prediction_view == "Water probability":
            overlay_mask = np.isfinite(probability) & display_mask
            overlay_strength = np.nan_to_num(probability, nan=0.0)
        else:
            overlay_mask = (predicted == 1) & display_mask
            overlay_strength = overlay_mask.astype(np.float32)
    elif overlay_name == "Hand labels":
        overlay_mask = (reference == 1) & base_valid
        overlay_strength = overlay_mask.astype(np.float32)
    elif overlay_name == "Permanent water":
        overlay_mask = permanent & base_valid
        overlay_strength = overlay_mask.astype(np.float32)

    base_image = image
    if overlay_name != "None":
        image = blend_overlay(image, overlay_strength, overlay_mask, COLORS[overlay_name], overlay_opacity)

    def legend(name: str) -> str:
        return f'<span style="color:rgb{COLORS[name]};font-size:1.2rem">■</span> {name} water pixels'

    left, right = st.columns([4, 1] if side_by_side else [3, 1], gap="large")
    with left:
        if side_by_side:
            label_mask = (reference == 1) & base_valid
            label_image = blend_overlay(
                base_image, label_mask.astype(np.float32), label_mask, COLORS["Hand labels"], overlay_opacity
            )
            # (caption, image, overlay named in the legend); the middle panel needs an overlay other than the labels.
            base_caption = OPTICAL_BASE if base_band == OPTICAL_BASE else f"Radar ({base_band})"
            panels = [(base_caption, base_image, None)]
            if overlay_name not in ("None", "Hand labels"):
                panels.append((f"{overlay_name} overlay", image, overlay_name))
            panels.append(("Hand labels", label_image, "Hand labels"))
            for column, (caption, panel_image, name) in zip(st.columns(len(panels), gap="small"), panels):
                column.image(panel_image, caption=f"{chip_id} · {caption}", width="stretch")
                if name:
                    column.markdown(legend(name), unsafe_allow_html=True)
        else:
            st.image(image, caption=f"{chip_id} · {base_band} with {overlay_name} overlay", width="stretch")
            if overlay_name in COLORS:
                st.markdown(legend(overlay_name), unsafe_allow_html=True)
    with right:
        st.subheader("Chip details")
        radar_date = selected_chip["date"]
        st.metric("Sentinel-1 date", radar_date)
        if has_optical:
            optical_date = selected_chip.get("s2_date")
            st.metric("Sentinel-2 date", optical_date or "Unknown")
            if optical_date and radar_date and optical_date != radar_date:
                st.warning("Sentinel-1 and Sentinel-2 were acquired on different dates.")
        st.metric("Longitude", f"{float(selected_chip['lon']):.4f}°")
        st.metric("Latitude", f"{float(selected_chip['lat']):.4f}°")
        st.metric("Radar-valid pixels", f"{int(rasters['radar_valid'].sum()):,}")
        st.metric("Hand-labeled pixels", f"{int((rasters['radar_valid'] & (reference >= 0)).sum()):,}")

        if predicted is not None:
            valid_predictions = rasters["radar_valid"] & (predicted >= 0)
            flood = valid_predictions & (predicted == 1)
            if remove_permanent:
                flood &= ~permanent
            denominator = int(rasters["radar_valid"].sum())
            st.metric("Predicted flood pixels", f"{int(flood.sum()):,}")
            st.metric("Predicted flood share", f"{100 * flood.sum() / denominator:.1f}%" if denominator else "n/a")
            iou, precision, recall = binary_metrics(predicted, reference, rasters["radar_valid"])
            st.caption("Held-out comparison on hand-labeled pixels (display only; no threshold tuning).")
            st.metric("IoU", format_metric(iou))
            st.metric("Precision", format_metric(precision))
            st.metric("Recall", format_metric(recall))
        if prediction is not None and prediction_view == "Water probability":
            values = prediction[rasters["radar_valid"]]
            st.metric("Mean water probability", f"{float(np.nanmean(values)):.3f}")

    with st.expander("Bolivia chip index"):
        index = pd.DataFrame(chips)[["chip_id", "date", "lon", "lat"]]
        st.dataframe(index, hide_index=True, width="stretch")
    st.caption(
        "Binary flood overlays optionally mask the JRC permanent-water layer. "
        "Unlabeled reference pixels are excluded from the displayed Bolivia scores."
    )


if __name__ == "__main__":
    main()
