"""Triage page of the Bolivia dashboard: ranked chip list, chip map and a side-by-side chip view.

Streamlit adds this page to the sidebar of scripts/visualization/app.py:

    streamlit run scripts/visualization/app.py

The list ranks the chips by predicted flooded share and flags the least certain
ones for review (floodmap.triage). The map shows each chip's centre, colored by
the same share. Selecting a chip in the list, on the map or in the drop-down
shows its radar image, the model's prediction and the hand label side by side.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds app.py

from app import COLORS, DATA_DIR, MODEL_DIRS, cached_chip_index, cached_chip_rasters, cached_prediction_map  # noqa: E402

from floodmap.dashboard_data import blend_overlay, render_s1  # noqa: E402
from floodmap.dashboard_triage import HIGH_COLOR, LOW_COLOR, chip_row, fit_zoom, latest_pick, share_color  # noqa: E402
from floodmap.triage import REVIEW_SHARE, triage_table  # noqa: E402

CHIP_RADIUS_M = 2560  # a chip is 512 pixels of 10 m on a side
MAP_LAYER = "chips"
MAP_SIZE = (380, 480)  # narrowest width the map column gets, and its height, in pixels


@st.cache_data(show_spinner="Ranking chips...")
def cached_triage(data_dir: str, prediction_dir: str, chip_ids: tuple[str, ...]) -> tuple[pd.DataFrame, float]:
    rows = []
    for chip_id in chip_ids:
        rasters = cached_chip_rasters(data_dir, chip_id)
        valid = rasters["radar_valid"]
        probability, predicted = cached_prediction_map(prediction_dir, chip_id, valid.shape, valid)
        rows.append(chip_row(chip_id, probability, predicted, valid, rasters["hand"], rasters["jrc"] == 1))
    return triage_table(pd.DataFrame(rows))


def swatch(color: tuple[int, int, int]) -> str:
    return f'<span style="color:rgb{color};font-size:1.2rem">■</span>'


def chip_map(table: pd.DataFrame) -> pdk.Deck:
    highest = float(table["pred_flood_frac"].max())
    points = [
        {
            "chip_id": row.chip_id,
            "lon": row.lon,
            "lat": row.lat,
            "color": share_color(row.pred_flood_frac, highest),
            "line_width": 4 if row.review else 1,
            "summary": f"rank {row.rank}, {row.pred_flood_frac:.1%} predicted flooded"
                       + (", flagged for review" if row.review else ""),
        }
        for row in table.itertuples()
    ]
    layer = pdk.Layer(
        "ScatterplotLayer",
        id=MAP_LAYER,
        data=points,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_line_color=[20, 20, 20],
        get_line_width="line_width",
        line_width_units=pdk.types.String("pixels"),  # a bare string would be read as an expression
        get_radius=CHIP_RADIUS_M,
        radius_min_pixels=8,
        stroked=True,
        pickable=True,
        auto_highlight=True,
    )
    lons, lats = [point["lon"] for point in points], [point["lat"] for point in points]
    view = pdk.ViewState(
        longitude=(min(lons) + max(lons)) / 2,
        latitude=(min(lats) + max(lats)) / 2,
        zoom=fit_zoom(max(lons) - min(lons), max(lats) - min(lats), *MAP_SIZE),
    )
    # A fixed light basemap, so the light-to-dark color scale reads the same in either app theme.
    return pdk.Deck(layers=[layer], initial_view_state=view, map_style="light", tooltip={"text": "{chip_id}\n{summary}"})


def main() -> None:
    st.set_page_config(page_title="Bolivia triage list", page_icon="🌊", layout="wide")
    st.title("Bolivia triage list")
    st.caption(
        "Chips ranked by predicted flooded share, with the least certain predictions flagged for review. "
        "Select a chip in the list, on the map or in the drop-down to compare radar, prediction and hand label."
    )

    try:
        chips = cached_chip_index(str(DATA_DIR))
    except (OSError, ValueError) as exc:
        st.error(f"Could not load Bolivia chip metadata from {DATA_DIR}: {exc}")
        st.info("Stage the Bolivia rasters first; see docs/VISUALIZATION.md.")
        st.stop()
    models = [name for name, path in MODEL_DIRS.items() if path.is_dir() and any(path.rglob("*.parquet"))]
    if not models:
        st.error(f"No model predictions found under {DATA_DIR / 'predictions'}.")
        st.info("The triage list needs a prediction table; see docs/VISUALIZATION.md.")
        st.stop()

    with st.sidebar:
        st.header("Triage")
        model = st.selectbox("Model", models)
        base_band = st.selectbox("Sentinel-1 base", ["VV", "VH", "S1 composite"])
        opacity = st.slider("Overlay opacity", min_value=0.1, max_value=1.0, value=0.65, step=0.05)

    try:
        table, cutoff = cached_triage(str(DATA_DIR), str(MODEL_DIRS[model]), tuple(chip["chip_id"] for chip in chips))
    except (OSError, ValueError) as exc:
        st.error(f"Could not build the triage list for {model}: {exc}")
        st.stop()
    index = pd.DataFrame(chips)[["chip_id", "date", "lon", "lat"]].astype({"lon": float, "lat": float})
    table = table.merge(index, on="chip_id", how="left")

    list_column, map_column = st.columns([3, 2], gap="large")
    with list_column:
        st.subheader("Triage list")
        shown = pd.DataFrame({
            "Rank": table["rank"],
            "Chip": table["chip_id"],
            "Review": np.where(table["review"], "Review", ""),
            "Predicted": 100 * table["pred_flood_frac"],
            "Labeled": 100 * table["true_flood_frac"],
            "Uncertainty": table["mean_entropy"],
        })
        picked_rows = st.dataframe(
            shown,
            hide_index=True,
            width="stretch",
            height=35 * (len(shown) + 1) + 3,
            on_select="rerun",
            selection_mode="single-row",
            key="triage_rows",
            column_config={
                "Predicted": st.column_config.NumberColumn(format="%.1f%%", help="Predicted flooded share"),
                "Labeled": st.column_config.NumberColumn(format="%.1f%%", help="Flooded share in the hand labels"),
                "Uncertainty": st.column_config.NumberColumn(format="%.3f", help="Mean entropy in bits"),
            },
        ).selection.rows
        st.caption(
            f"Predicted and Labeled are flooded shares of the hand-labeled pixels, outside permanent water. "
            f"Uncertainty is the mean entropy of the water probabilities in bits (0 = certain, 1 = coin flip). "
            f"The {REVIEW_SHARE:.0%} least certain chips are marked Review ({int(table['review'].sum())} of "
            f"{len(table)}, mean entropy of {cutoff:.3f} or more). Labeled is the reference; a real run would not have it."
        )
    with map_column:
        st.subheader("Chip map")
        picked_points = st.pydeck_chart(
            chip_map(table), on_select="rerun", selection_mode="single-object", key="chip_map", height=MAP_SIZE[1],
        ).selection.objects.get(MAP_LAYER, [])
        highest = float(table["pred_flood_frac"].max())
        st.markdown(
            f"Predicted flooded share: {swatch(LOW_COLOR)} 0% to {swatch(HIGH_COLOR)} {highest:.0%}. "
            "A thick outline marks a chip flagged for review.",
            unsafe_allow_html=True,
        )

    chip_ids = table["chip_id"].tolist()
    latest_pick(
        st.session_state,
        {
            "table": chip_ids[picked_rows[0]] if picked_rows else None,
            "map": picked_points[0]["chip_id"] if picked_points else None,
        },
        default=chip_ids[0],
    )
    if st.session_state["chip"] not in chip_ids:
        st.session_state["chip"] = chip_ids[0]

    st.subheader("Chip view")
    ranks = dict(zip(table["chip_id"], table["rank"]))
    chip_id = st.selectbox("Chip", chip_ids, key="chip", format_func=lambda chip: f"{ranks[chip]}. {chip}")
    row = table.set_index("chip_id").loc[chip_id]
    try:
        rasters = cached_chip_rasters(str(DATA_DIR), chip_id)
        valid = rasters["radar_valid"]
        base = render_s1(rasters["s1"], valid, base_band)
        _, predicted = cached_prediction_map(str(MODEL_DIRS[model]), chip_id, valid.shape, valid)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load {chip_id}: {exc}")
        st.stop()

    numbers = st.columns(5)
    numbers[0].metric("Rank", f"{int(row['rank'])} of {len(table)}")
    numbers[1].metric("Predicted flooded", f"{row['pred_flood_frac']:.1%}")
    numbers[2].metric("Labeled flooded", f"{row['true_flood_frac']:.1%}")
    numbers[3].metric("Uncertainty", f"{row['mean_entropy']:.3f} bits")
    numbers[4].metric("Review", "Flagged" if row["review"] else "Not flagged")

    water = {
        model: (predicted == 1) & valid,
        "Hand labels": (rasters["hand"] == 1) & valid,
    }
    panels = st.columns(3, gap="medium")
    panels[0].image(base, caption=f"Radar ({base_band})", width="stretch")
    for panel, (name, mask) in zip(panels[1:], water.items()):
        image = blend_overlay(base, mask.astype(np.float32), mask, COLORS[name], opacity)
        title = f"{name} prediction" if name == model else "Hand label"
        panel.image(image, caption=title, width="stretch")
        panel.markdown(f"{swatch(COLORS[name])} {name} water pixels", unsafe_allow_html=True)
    st.caption(f"{chip_id} · {row['date']} · {row['lon']:.4f}°, {row['lat']:.4f}°. Black pixels have no radar data.")


if __name__ == "__main__":
    main()
