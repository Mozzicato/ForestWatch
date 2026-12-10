"""ForestWatch Sentinel dashboard. Run with: streamlit run app.py"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from forestwatch import alerts, pipeline
from forestwatch.sim import YEARS
from forestwatch.viz import base_ax, detection_map, false_colour, forecast_map

CACHE = Path(__file__).parent / ".cache" / "forecaster.pkl"
PRACTICE = "Practice scene: synthetic data. Figures show the method works, not real-world accuracy."

st.set_page_config(page_title="ForestWatch Sentinel", page_icon="🌳", layout="wide")


@st.cache_resource(show_spinner="Training the forecast model on practice scenes (first run only)...")
def get_trained():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    trained = pipeline.train_forecaster()
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(pickle.dumps(trained))
    return trained


@st.cache_resource(show_spinner="Running detection and forecast...")
def get_scene(seed):
    return pipeline.run_scene(seed, get_trained())


# ---------- sidebar ----------
st.sidebar.title("🌳 ForestWatch Sentinel")
st.sidebar.caption("Detect forest loss, forecast where clearing comes next, and verify it on the ground.")
seed = st.sidebar.selectbox("Practice scene", [100, 101, 102, 103, 104, 105],
                            format_func=lambda s: f"Cross River reserve, scene {s}")
st.sidebar.markdown("**Study area:** 6 km x 6 km, 10 m pixels, 300 m forecast cells")
st.sidebar.warning(PRACTICE)

trained = get_trained()
scene = get_scene(seed)
det = scene["det"]

st.title("ForestWatch Sentinel")
st.caption(f"Year {YEARS - 2} baseline vs year {YEARS - 1} current image · {PRACTICE}")

ds, cs, fs = scene["det_scores"], scene["cause_scores"], scene["fc_scores"]
hits = sum(w["hit"] for w in scene["watch"])
m = st.columns(5)
m[0].metric("Loss alerts", len(det["alerts"]), f"{sum(a['area_ha'] for a in det['alerts']):.1f} ha")
m[1].metric("Detection F1", f"{ds['f1']:.2f}", f"P {ds['precision']:.2f} · R {ds['recall']:.2f}", delta_color="off")
m[2].metric("Cause labels correct", f"{cs['correct']}/{cs['total']}")
m[3].metric("Forecast: top 15% capture", f"{fs['capture']:.0%}", "random 15%", delta_color="off")
m[4].metric("Watch-list hits", f"{hits}/10", f"AUC {fs['auc']:.2f}", delta_color="off")

tab_d, tab_f, tab_v = st.tabs(["1 · Detect", "2 · Forecast", "3 · Verify"])

# ---------- detect ----------
with tab_d:
    left, right = st.columns([1.1, 1])
    with left:
        view = st.radio("Image", ["Current with loss", "Baseline", "Current"], horizontal=True)
        if view == "Current with loss":
            st.pyplot(detection_map(scene))
        else:
            r, n = scene["base"] if view == "Baseline" else scene["cur"]
            fig, ax = base_ax()
            ax.imshow(false_colour(r, n))
            st.pyplot(fig)
        st.caption("Pale areas are masked cloud. Numbers match the alert IDs.")
    with right:
        st.subheader("Loss alerts")
        df = pd.DataFrame(det["alerts"])[["id", "cause", "area_ha", "confidence", "lat", "lon"]]
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={
                "area_ha": st.column_config.NumberColumn("hectares", format="%.1f"),
                "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                "lat": st.column_config.NumberColumn(format="%.4f"),
                "lon": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        pick = st.selectbox("Alert message to send", df["id"], format_func=lambda i: f"Alert #{i}")
        st.code(alerts.detection_message(det["alerts"][pick - 1]), language=None, wrap_lines=True)

# ---------- forecast ----------
with tab_f:
    which = st.radio("Forecast", ["Check last year's forecast", f"Watch list for year {YEARS}"], horizontal=True)
    checking = which.startswith("Check")
    left, right = st.columns([1.1, 1])
    if checking:
        p, valid, watch = scene["p"], scene["valid"], scene["watch"]
    else:
        p, valid = trained["model"].predict_proba(scene["Xn"])[:, 1], scene["valid_n"]
        watch = scene["next_watch"]
    with left:
        st.pyplot(forecast_map(scene, p, valid, watch, show_truth=checking))
        if checking:
            st.caption("Forecast made from imagery up to the year before. Boxes are the top-10 watch cells "
                       "(green = clearing happened, cyan = no clearing). × marks every cell that was actually cleared.")
        else:
            st.caption("Forecast from all imagery to date: where to send monitors next.")
    with right:
        st.subheader("Watch list")
        wdf = pd.DataFrame(watch)[["cell", "risk", "reason", "lat", "lon"] + (["hit"] if checking else [])]
        st.dataframe(wdf, hide_index=True, width="stretch",
                     column_config={"risk": st.column_config.ProgressColumn("risk", min_value=0, max_value=1, format="%.2f"),
                                    "lat": st.column_config.NumberColumn(format="%.4f"),
                                    "lon": st.column_config.NumberColumn(format="%.4f"),
                                    "hit": st.column_config.CheckboxColumn("cleared?")})
        if checking:
            st.info(f"Top 15% of forest cells caught **{fs['capture']:.0%}** of the {fs['positives']} cleared cells "
                    f"(random picking: 15%). Ranking AUC {fs['auc']:.2f}. The forecast is the weakest part: "
                    "expect lower scores on real imagery.")

# ---------- verify ----------
with tab_v:
    st.markdown("Each watch-list cell becomes a message to a ranger or community monitor. "
                "Their YES / NO reply becomes a new training label.")
    key = f"replies_{seed}"
    if key not in st.session_state:
        st.session_state[key] = pipeline.collect_replies(scene, seed)
    replies = st.session_state[key]

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.subheader("Field replies")
        st.caption("Replies are simulated (a monitor who is right 90% of the time). Change any reply to try the loop.")
        for i, r in enumerate(replies):
            a, b, c = st.columns([1, 3, 1.2])
            a.markdown(f"**{r['cell']}**")
            with b.expander(r["reason"]):
                st.write(alerts.watch_message(r))
            r["reply"] = c.radio("reply", ["YES", "NO"], index=0 if r["reply"] == "YES" else 1,
                                 key=f"{key}_{i}", horizontal=True, label_visibility="collapsed")
    with c2:
        st.subheader("Reply log")
        log = pd.DataFrame([dict(cell=r["cell"], reply=r["reply"], truth="cleared" if r["hit"] else "not cleared")
                            for r in replies])
        agree = (log["reply"].eq("YES") == log["truth"].eq("cleared")).mean()
        k1, k2 = st.columns(2)
        k1.metric("Answered", f"{len(log)}/{len(log)}")
        k2.metric("YES replies", int(log["reply"].eq("YES").sum()))
        st.dataframe(log, hide_index=True, width="stretch")
        st.caption(f"Simulated replies match ground truth for {agree:.0%} of cells.")

        if st.button("Retrain with these replies", type="primary", width="stretch"):
            with st.spinner("Refitting the forecast with reply labels..."):
                st.session_state[f"retrained_{seed}"] = pipeline.retrain_with_replies(trained, scene, replies)
        rt = st.session_state.get(f"retrained_{seed}")
        if rt:
            before = [w["cell"] for w in scene["next_watch"]]
            after = [w["cell"] for w in rt["next_watch"]]
            st.success(f"Retrained on {len(replies)} new labels (weight {pipeline.REPLY_WEIGHT}x). "
                       f"{len(set(after) - set(before))} of the 10 next-year watch cells changed.")
            st.dataframe(pd.DataFrame({"before": before, "after": after}), hide_index=True, width="stretch")

with st.expander("How it works"):
    st.markdown(
        "**Detect.** Compare NDVI between a baseline and a current image, mask cloud, keep forest that dropped sharply, "
        "group nearby pixels into patches and label the likely cause from patch shape and the spectrum left behind.\n\n"
        "**Forecast.** Score each 300 m forest cell with a gradient-boosted model on eight features "
        "(forest left, nearby and recent clearing, distance to clearing and roads, edge). The ten riskiest cells form the watch list.\n\n"
        "**Verify.** Send each watch cell to a monitor; YES/NO replies are added as weighted labels and the model is refit.\n\n"
        "**Real data path:** Sentinel-2 optical and Sentinel-1 radar imagery, with Hansen Global Forest Change labels for training and testing. "
        "Alerts go only to named forestry officers and trusted monitors, never to a public map."
    )
