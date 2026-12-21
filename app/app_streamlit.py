from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from math import pi
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.service import Predictor, get_predictor

# Column name -> (quantity, short widget label, unit, default, step)
FEATURES = {
    "b_mm": ("Beam width", r"Width $b$", "mm", 200.0, 1.0),
    "d_mm": ("Effective depth", r"Effective depth $d$", "mm", 254.0, 1.0),
    "fc_MPa": ("Concrete compressive strength", r"Concrete $f_\mathrm{c}$", "MPa", 39.6, 0.1),
    "Af_mm2": ("FRP reinforcement area", r"FRP area $A_\mathrm{f}$", "mm²", 393.0, 1.0),
    "Ef_GPa": ("FRP elastic modulus", r"FRP $E_\mathrm{f}$", "GPa", 48.7, 0.1),
    "ffu_MPa": ("FRP tensile strength", r"FRP $f_\mathrm{fu}$", "MPa", 995.0, 1.0),
}
MODES = {"CC": "concrete crushing", "FR": "FRP rupture"}
PAGE_STYLE = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }
</style>
"""


def number_input(feature: str, help_text: str | None = None) -> float:
    quantity, label, unit, default, step = FEATURES[feature]
    return st.number_input(
        f"{label} ({unit})",
        min_value=0.01,
        value=default,
        step=step,
        format="%g",
        key=feature,
        help=help_text or quantity,
    )


def bar_area(count, diameter):
    return count * (pi / 4.0) * diameter**2


def section_svg(width: float, depth: float, count: int) -> str:
    scale = min(222.0 / width, 132.0 / depth)
    section_width = width * scale
    left = 189.0 - section_width / 2.0
    right = left + section_width
    top = 43.0
    centroid = top + depth * scale
    bottom = centroid + 18.0
    bar_radius = min(5.3, 0.24 * section_width / count)
    bars = "".join(
        f'<circle cx="{left + section_width * (i + 0.5) / count:g}" cy="{centroid:g}" '
        f'r="{bar_radius:g}" fill="#a85512" stroke="#71370e" />'
        for i in range(count)
    )
    arrow = right + 24.0
    return f"""
    <svg viewBox="0 0 420 200" xmlns="http://www.w3.org/2000/svg"
         role="img" aria-label="Section sketch with beam width and effective depth">
      <rect x="{left:g}" y="{top:g}" width="{section_width:g}" height="{bottom-top:g}"
            fill="#e2e8ef" stroke="#34485b" stroke-width="1.4"/>
      <path d="M {left:g} {centroid:g} H {right:g}"
            stroke="#667789" stroke-dasharray="3 4"/>
      {bars}
      <g stroke="#526879" stroke-width="1" fill="none">
        <path d="M {left:g} 24 H {right:g} M {left:g} 19 V 30 M {right:g} 19 V 30"/>
        <path d="M {arrow:g} {top:g} V {centroid:g}
                 M {arrow-5:g} {top:g} h 10 M {arrow-5:g} {centroid:g} h 10"/>
      </g>
      <g fill="#24384c" font-family="system-ui,sans-serif" font-size="14" text-anchor="middle">
        <text x="189" y="16">{width:g} mm</text>
        <text x="{arrow+34:g}" y="{(top+centroid)/2+5:g}">{depth:g} mm</text>
      </g>
    </svg>
    """


def out_of_range(frame: pd.DataFrame, predictor: Predictor) -> pd.DataFrame:
    return pd.DataFrame(
        {
            feature: ~frame[feature].between(lower, upper)
            for feature, (lower, upper) in predictor.metadata["development_ranges"].items()
        },
        index=frame.index,
    )


def single_specimen(predictor: Predictor) -> None:
    inputs, outputs = st.columns([1.1, 1], gap="large")
    with inputs, st.container(border=True):
        st.markdown("**Section**")
        width_col, depth_col = st.columns(2)
        with width_col:
            width = number_input("b_mm")
        with depth_col:
            depth = number_input("d_mm", "Distance from the compression face to the FRP centroid.")

        st.markdown("**Materials**")
        concrete_col, modulus_col, strength_col = st.columns(3)
        with concrete_col:
            concrete = number_input("fc_MPa", "Concrete compressive strength (cylinder basis).")
        with modulus_col:
            modulus = number_input("Ef_GPa")
        with strength_col:
            strength = number_input("ffu_MPa")

        st.markdown("**Tension reinforcement**")
        layout = st.radio(
            "Reinforcement given as",
            ["Total area", "Bar count and diameter"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if layout == "Total area":
            area = number_input("Af_mm2")
            sketch_bars = 4
        else:
            count_col, diameter_col = st.columns(2)
            with count_col:
                sketch_bars = st.number_input("Number of bars", min_value=1, max_value=100, value=4, step=1)
            with diameter_col:
                diameter = st.number_input("Bar diameter (mm)", min_value=0.01, value=11.2, step=0.1, format="%g")
            area = bar_area(sketch_bars, diameter)
            st.caption(f"Reinforcement area $A_\\mathrm{{f}}$ = {area:.1f} mm²")

    beam = dict(zip(FEATURES, (width, depth, concrete, area, modulus, strength)))
    with outputs, st.container(border=True):
        try:
            prediction = predictor.predict_records([beam])[0]
        except ValueError as exc:
            st.error(str(exc))
            prediction = None
        if prediction is not None:
            moment = prediction["predicted_moment_kNm"]
            st.metric("Ultimate moment", f"{moment:.1f} kN·m")
            st.markdown(
                f"Predicted failure mode: **{MODES[prediction['predicted_failure_mode']]}**  \n"
                f"FRP rupture probability: **{100 * prediction['p_fr']:.1f} %**"
            )
            if moment <= 0:
                st.warning("The model returned a non-positive moment for these inputs.")
        flagged = out_of_range(pd.DataFrame([beam]), predictor).iloc[0]
        if flagged.any():
            names = ", ".join(FEATURES[feature][0].lower() for feature in flagged[flagged].index)
            st.warning(f"Outside the development range: {names}.")
        _, sketch_col, _ = st.columns([1, 8, 1])
        with sketch_col:
            st.image(section_svg(width, depth, sketch_bars).strip(), width="stretch")
        detail = " Bar count is illustrative." if layout == "Total area" else ""
        st.caption("Effective depth is measured to the FRP centroid." + detail)
        if prediction is not None:
            with st.expander("Sectional diagnostics"):
                st.write(f"Sectional moment: **{prediction['mixed_section_moment_kNm']:.1f} kN·m**")
                st.write(f"Relative force imbalance: **{prediction['equilibrium_residual']:.3f}**")
                st.caption("Means over the five networks of the sectional terms implied by their neutral-axis estimates.")


def read_batch(contents: bytes) -> pd.DataFrame:
    data = pd.read_csv(BytesIO(contents))
    if data.empty:
        raise ValueError("The CSV contains a header but no beam records.")
    if "Af_mm2" not in data and {"n_bars", "bar_diameter_mm"} <= set(data):
        counts = pd.to_numeric(data["n_bars"], errors="coerce")
        diameters = pd.to_numeric(data["bar_diameter_mm"], errors="coerce")
        good = counts.gt(0) & counts.mod(1).eq(0) & np.isfinite(diameters) & diameters.gt(0)
        if not good.all():
            row = good.index[~good][0] + 1
            raise ValueError(f"Data row {row} requires a positive whole bar count and a positive finite diameter.")
        data["Af_mm2"] = bar_area(counts, diameters)
    return data


def batch_csv(predictor: Predictor) -> None:
    upload_col, columns_col = st.columns([1.4, 1], gap="large")
    with columns_col:
        st.markdown("**Required columns**")
        st.dataframe(
            [dict(Column=name, Quantity=spec[0], Unit=spec[2]) for name, spec in FEATURES.items()],
            hide_index=True,
            width="stretch",
        )
        st.caption("Instead of `Af_mm2`, the columns `n_bars` and `bar_diameter_mm` (mm) can be supplied.")
        st.download_button(
            "Download CSV template",
            data=(ROOT / "sample_input.csv").read_bytes(),
            file_name="frp_beam_inputs.csv",
            mime="text/csv",
            on_click="ignore",
        )
    with upload_col:
        st.markdown("**Beam data**")
        uploaded = st.file_uploader(
            "Beam data",
            type=["csv"],
            label_visibility="collapsed",
            help="One specimen per row, with the column names in the template.",
        )
        if uploaded is None:
            st.caption("Upload a CSV file with one specimen per row.")
            return
        contents = uploaded.getvalue()
        fingerprint = sha256(contents).digest()
        try:
            data = read_batch(contents)
        except ValueError as exc:
            st.error(f"Could not read beam data: {exc}")
            return
        st.caption(f"{len(data):,} specimen rows · showing up to five")
        st.dataframe(data.head(), hide_index=True, width="stretch")
        if st.button("Predict batch", type="primary"):
            st.session_state.pop("batch_prediction", None)
            try:
                result = predictor.predict_dataframe(data)
                result["outside_development_range"] = out_of_range(result, predictor).any(axis=1)
                st.session_state.batch_prediction = (fingerprint, result)
            except ValueError as exc:
                st.error(str(exc))
    saved = st.session_state.get("batch_prediction")
    if saved is not None and saved[0] == fingerprint:
        result = saved[1]
        outside = int(result["outside_development_range"].sum())
        if outside:
            st.warning(f"{outside:,} of {len(result):,} specimens had at least one input outside the development range.")
        columns = ["predicted_moment_kNm", "predicted_failure_mode", "p_fr", "outside_development_range"]
        st.dataframe(
            result[list(FEATURES) + columns],
            hide_index=True,
            width="stretch",
            column_config={
                "predicted_moment_kNm": st.column_config.NumberColumn("Ultimate moment (kN·m)", format="%.1f"),
                "predicted_failure_mode": "Mode",
                "p_fr": st.column_config.NumberColumn("FRP rupture probability", format="%.3f"),
                "outside_development_range": "Outside development range",
            },
        )
        st.download_button(
            "Download predictions",
            data=result.to_csv(index=False),
            file_name="frp_predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )


def model_scope(predictor: Predictor) -> None:
    run = predictor.metadata["source_run"]
    text_col, ranges_col = st.columns([1.4, 1], gap="large")
    with text_col:
        st.markdown("**Model**")
        st.write(
            f"The estimate is the mean of {run['ensemble_members']} PINNs, each fitted and fine-tuned on "
            f"{run['development_specimens']} specimens using settings selected by {run['validation_folds']}-fold "
            "cross-validation. The networks differ only in their initialisation seed."
        )
        st.write(
            "In each network, capacity estimates for crushing and rupture are blended using the predicted rupture "
            "probability. The rupture probabilities of the networks are averaged, and FRP rupture is reported when "
            f"the mean is at least {predictor.threshold:.2f}. The sectional terms use the concrete stress–strain "
            "relation of EN 1992-1-1:2023."
        )
        st.markdown("**Scope**")
        st.write(
            "The model covers simply supported concrete beams with internal longitudinal FRP bars and "
            "flexural failure by concrete crushing or FRP rupture. The estimate is an ultimate test-scale "
            "moment for research use. Design checks require a code-based resistance and the applicable safety factors."
        )
    with ranges_col:
        st.markdown("**Development input ranges**")
        ranges = [
            dict(Input=FEATURES[feature][0], Range=f"{lower:g} – {upper:g}", Unit=FEATURES[feature][2])
            for feature, (lower, upper) in predictor.metadata["development_ranges"].items()
        ]
        st.dataframe(ranges, hide_index=True, width="stretch")
        st.caption("Observed ranges for individual inputs. Combinations inside them can still be unfamiliar to the model.")


def main() -> None:
    st.set_page_config(page_title="FRP-RC flexural capacity", layout="wide")
    st.html(PAGE_STYLE)
    st.title("FRP-RC flexural capacity")
    st.write(
        "Ultimate moment and failure mode of concrete beams reinforced with FRP bars, "
        "from a physics-informed neural network ensemble."
    )
    predictor = get_predictor()

    single, batch, scope = st.tabs(["Single specimen", "Batch CSV", "Model and scope"])
    with single:
        single_specimen(predictor)
    with batch:
        batch_csv(predictor)
    with scope:
        model_scope(predictor)


if __name__ == "__main__":
    main()
