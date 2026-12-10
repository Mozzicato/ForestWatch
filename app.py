"""ForestWatch Sentinel dashboard. Run with: streamlit run app.py

Two views:
- Study area: real Sentinel-2 and Hansen results for the Oban forest belt (reads the built files in web/).
- Practice forest: the full detect -> forecast -> verify loop on synthetic scenes, with retraining on replies.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from forestwatch import alerts, forecast as fc, pipeline
from forestwatch.sim import CAUSES, SIZE, YEARS

ROOT = Path(__file__).parent
WEB = ROOT / "web"
CACHE = ROOT / ".cache" / "forecaster.pkl"

PAPER, INK, MUTED, RULE, CANOPY = "#edf0ea", "#15211b", "#56645b", "#c9d2c9", "#1d5a3b"
INK_RGB = (21, 33, 27)
LOSS, DETECT, RISK = (242, 194, 48), (34, 211, 238), (224, 71, 91)
CAUSE_RGB = {1: LOSS, 2: RISK, 3: (168, 120, 255), 4: DETECT}

st.set_page_config(page_title="ForestWatch Sentinel", page_icon="🌳", layout="wide", initial_sidebar_state="collapsed")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1360px; }}
  [data-testid="stSidebarCollapsedControl"], [data-testid="stToolbarActions"] {{ display: none; }}
  h1, h2, h3 {{ font-variation-settings: "wdth" 70; letter-spacing: -.01em; }}
  h1 {{ font-weight: 850 !important; font-size: 2.6rem !important; line-height: 1 !important; padding: 0 !important; }}
  h3 {{ font-weight: 750 !important; font-size: 1.35rem !important; }}
  .mark {{ font-weight: 800; font-size: 1.15rem; font-variation-settings: "wdth" 80; padding-top: .35rem; }}
  .sub {{ color: {MUTED}; margin: .35rem 0 1.1rem; max-width: 70ch; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: .88rem; color: {MUTED}; margin-top: -.2rem; }}
  .legend i {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; vertical-align: -1px;
               box-shadow: inset 0 0 0 1px rgba(0,0,0,.15); }}
  .score {{ display: grid; grid-template-columns: 1fr auto; gap: 2px 16px; padding: 12px 0; border-top: 1px solid {RULE}; }}
  .score:last-of-type {{ border-bottom: 1px solid {RULE}; }}
  .score b {{ font-size: .98rem; }}
  .score .v {{ font-weight: 800; font-variation-settings: "wdth" 75; font-size: 1.55rem; line-height: 1; text-align: right; font-variant-numeric: tabular-nums; }}
  .score .d {{ color: {MUTED}; font-size: .85rem; }}
  .score .s {{ font-size: .82rem; font-weight: 700; text-align: right; }}
  .ok {{ color: {CANOPY}; }} .no {{ color: #b3283a; }} .wait {{ color: {MUTED}; }}
  .bar {{ grid-column: 1 / -1; position: relative; height: 10px; background: #e3e8e1; border-radius: 3px; margin-top: 6px; }}
  .bar span {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; }}
  .bar em {{ position: absolute; top: -3px; bottom: -3px; border-left: 2px solid {INK}; }}
  .stats {{ display: grid; grid-template-columns: repeat(var(--n, 4), minmax(0, 1fr)); gap: 18px; margin: .4rem 0 1.2rem; }}
  .stats b {{ display: block; font-weight: 800; font-variation-settings: "wdth" 75; font-size: 1.7rem; line-height: 1.1; font-variant-numeric: tabular-nums; }}
  .stats span {{ font-size: .85rem; color: {MUTED}; }}
  .sms {{ background: #fff; border: 1px solid {RULE}; border-radius: 16px 16px 16px 4px; padding: 12px 15px; font-size: .95rem; line-height: 1.45; }}
  .sms small {{ display: block; color: {MUTED}; font-size: .78rem; margin-bottom: 4px; }}
  .note {{ border-left: 4px solid {CANOPY}; padding: 2px 0 2px 14px; color: #2c3a32; font-size: .95rem; margin: .8rem 0; }}
  .note.warn {{ border-color: rgb{LOSS}; }}
  .cell {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .reason {{ color: {MUTED}; font-size: .9rem; }}
  @media (max-width: 760px) {{ .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} h1 {{ font-size: 2rem !important; }} }}
</style>
""", unsafe_allow_html=True)


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i style="background:rgb{c}"></i>{t}</span>' for t, c in items) + "</div>"


def stats(items):
    return f'<div class="stats" style="--n:{len(items)}">' + "".join(f"<div><b>{v}</b><span>{t}</span></div>" for v, t in items) + "</div>"


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------- header ----------------
left, right = st.columns([3, 2], vertical_alignment="center")
left.markdown('<div class="mark">ForestWatch Sentinel</div>', unsafe_allow_html=True)
with right:
    start = "Practice forest" if st.query_params.get("view") == "practice" else "Study area"
    view = st.segmented_control("View", ["Study area", "Practice forest"], default=start,
                                label_visibility="collapsed", key="view") or start


# =============== STUDY AREA (real data) ===============
@st.cache_data
def site_data():
    return json.loads((WEB / "results.json").read_text())


@st.cache_data
def real_map(season, layers):
    img = Image.open(WEB / "img" / ("before.jpg" if season == "before" else "after.jpg")).convert("RGBA")
    for name in ("risk", "loss", "detected"):
        if name in layers:
            img = Image.alpha_composite(img, Image.open(WEB / "img" / f"layer_{name}.png").convert("RGBA"))
    return img.convert("RGB")


def score_row(title, desc, value, status, cls, frac=None, target=None, colour=CANOPY):
    bar = ""
    if frac is not None:
        bar = (f'<div class="bar"><span style="width:{frac * 100:.1f}%;background:{colour}"></span>'
               f'<em style="left:{target * 100}%" title="target"></em></div>')
    return (f'<div class="score"><b>{title}</b><div class="v">{value}</div><div class="d">{desc}</div>'
            f'<div class="s {cls}">{status}</div>{bar}</div>')


def study_area():
    if not (WEB / "results.json").exists():
        st.info("Real-data results are not built yet. Run `python validate_real.py`, then `python build_site.py`.")
        return
    s = site_data()
    real = s["real"]
    fm, d = real["forecast"]["mean"], real["detection"]
    st.title("Oban forest belt, Cross River State")
    st.markdown('<p class="sub">Real Sentinel-2 images and Hansen forest-loss data for an area about 22 km across. '
                "The forecast was tested here without ever training on this area.</p>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        names = {"Forecast for 2024": "risk", "Clearing in 2024": "loss", "Found by ForestWatch": "detected"}
        season = st.segmented_control("Image", ["Before", "After"], default="After", key="season",
                                      help="Before: dry season Dec 2022 to Feb 2023. After: Dec 2024 to Feb 2025.") or "After"
        picked = st.pills("Layers on the map", list(names), selection_mode="multi",
                          default=["Forecast for 2024", "Clearing in 2024"], key="layers") or []
        st.image(real_map(season.lower(), tuple(sorted(names[p] for p in picked))), width="stretch",
                 caption=("Dry season Dec 2022 to Feb 2023" if season == "Before" else "Dry season Dec 2024 to Feb 2025"))
        st.markdown(legend([("Forecast: top 15% risk cells for 2024, from data up to 2023", RISK),
                            ("Clearing in 2024 (Hansen)", LOSS), ("Found by ForestWatch", DETECT)]), unsafe_allow_html=True)

    with c2:
        st.subheader("Against the targets")
        st.markdown(
            score_row("Forecast", "Next year's clearing caught by the top 15% of cells. Target 40%, random 15%.",
                      f"{fm['model_capture']:.0%}", "Target met" if fm["model_capture"] >= .4 else "Below target",
                      "ok" if fm["model_capture"] >= .4 else "no", fm["model_capture"], .4)
            + score_row("Detection recall", "Share of 2024 clearing found. Target 80%.", f"{d['pixel']['recall']:.0%}",
                        "Below target", "no", d["pixel"]["recall"], .8, f"rgb{RISK}")
            + score_row("Detection precision", "Share of detections that were real clearing. Target 80%.",
                        f"{d['pixel']['precision']:.0%}", "Below target", "no", d["pixel"]["precision"], .8, f"rgb{RISK}")
            + score_row("Cause labels", "Needs field visits or high-detail imagery.", "–", "Not tested", "wait")
            + score_row("Field replies", "Measured in the field pilot, Feb to Apr 2027.", "–", "Not tested", "wait"),
            unsafe_allow_html=True)

        st.subheader("Forecast, year by year")
        rows = [{"Year": str(r["year"]), "Top 15% caught": r["model"]["capture"] * 100, "Simple rule": r["rule"]["capture"] * 100,
                 "AUC": r["model"]["auc"], "Hits in top 10": r["model"]["watch_hits"]}
                for r in real["forecast"]["per_year"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Top 15% caught": st.column_config.NumberColumn(format="%.0f%%"),
            "Simple rule": st.column_config.NumberColumn(format="%.0f%%"),
            "AUC": st.column_config.NumberColumn(format="%.2f")})
        rule_hits = np.mean([r["rule"]["watch_hits"] for r in real["forecast"]["per_year"]])
        st.markdown(f'<div class="note">A plain "near recent clearing" rule catches {fm["rule_capture"]:.0%}, so the model adds '
                    f'{(fm["model_capture"] - fm["rule_capture"]) * 100:.0f} points overall. Its top ten cells are much better: '
                    f'{fm["model_watch_hits"]:.1f} real clearings a year against {rule_hits:.1f} for the rule.</div>',
                    unsafe_allow_html=True)
        with st.expander("Why detection misses so much"):
            st.markdown(
                f"Found **{d['patch']['true_found']} of {d['patch']['true_patches']}** clearings of half a hectare or more. "
                f"{d['patch']['detected_on_loss']} of {d['patch']['detected']} detections touch real 2024 clearing.\n\n"
                "- Dense canopy stays green in red and near-infrared light after selective logging.\n"
                "- Harmattan haze shifts the whole scene between dry seasons.\n"
                "- Some 2024 clearing is green again with crops by the next dry season.\n\n"
                "**Next:** shortwave-infrared bands, Sentinel-1 radar, every clear image through the year, "
                "and a classifier trained on Hansen labels.")


# =============== PRACTICE FOREST ===============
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


SCALE = 1.5  # draw 600 px scenes at 900 px
CS = fc.CELL * SCALE


def scene_rgb(red, nir):
    """Same false colour as the real map: forest green, bare ground earth-brown, cloud pale."""
    r = np.clip(red / 0.6, 0, 1)
    g = np.clip(nir / 0.7, 0, 1)
    img = np.stack([r * 0.92 + 0.08, g * 0.55 + r * 0.38 + 0.08, r * 0.38 + g * 0.08 + 0.05], -1) ** 0.9
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def upscale(arr):
    n = int(SIZE * SCALE)
    return Image.fromarray(arr).resize((n, n), Image.NEAREST)


def pin(draw, x, y, text, active=False):
    f = font(15)
    w = max(24, draw.textlength(text, font=f) + 12)
    draw.rounded_rectangle((x - w / 2, y - 12, x + w / 2, y + 12), 12, fill=INK if active else "white")
    draw.text((x, y), text, fill="white" if active else INK, font=f, anchor="mm")


def detect_image(s, selected):
    det = s["det"]
    img = scene_rgb(*s["cur"]).astype(float)
    img[det["cloud"]] = img[det["cloud"]] * 0.55 + 255 * 0.45
    lut = np.zeros(det["groups"].max() + 1, int)
    for a in det["alerts"]:
        lut[a["gid"]] = a["cause_id"]
    cause = lut[det["groups"]]
    for k, col in CAUSE_RGB.items():
        img[cause == k] = col
    im = upscale(img.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for a in det["alerts"]:
        pin(dr, a["col"] * SCALE + 22, a["row"] * SCALE - 16, str(a["id"]), a["id"] == selected)
    return im


def forecast_image(s, p, valid, watch, truth=None):
    base = upscale(scene_rgb(*s["cur"])).convert("RGBA")
    over = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    risk = np.where(valid, p, 0)
    top = risk.max() or 1
    for idx in np.nonzero(valid)[0]:
        r, c = divmod(int(idx), fc.N)
        alpha = int(170 * min(risk[idx] / top, 1) ** 0.8)
        if alpha > 8:
            dr.rectangle((c * CS, r * CS, (c + 1) * CS, (r + 1) * CS), fill=RISK + (alpha,))
    if truth is not None:
        for idx in np.nonzero(truth.ravel() & valid)[0]:
            r, c = divmod(int(idx), fc.N)
            x, y, k = (c + .5) * CS, (r + .5) * CS, CS * .2
            dr.line((x - k, y - k, x + k, y + k), fill=INK_RGB + (255,), width=3)
            dr.line((x - k, y + k, x + k, y - k), fill=INK_RGB + (255,), width=3)
    for w in watch:
        col = LOSS + (255,) if w["hit"] else (255, 255, 255, 255)
        dr.rectangle((w["c"] * CS, w["r"] * CS, (w["c"] + 1) * CS, (w["r"] + 1) * CS), outline=col, width=4)
    out = Image.alpha_composite(base, over)
    dr = ImageDraw.Draw(out)
    for i, w in enumerate(watch, start=1):
        pin(dr, w["c"] * CS + 4, w["r"] * CS + 4, str(i))
    return out.convert("RGB")


def practice():
    trained = get_trained()
    top_l, top_r = st.columns([3, 1], vertical_alignment="bottom")
    with top_l:
        st.title("Practice forest")
        st.markdown('<p class="sub">A generated 6 km reserve, used to build and test the whole loop before real data. '
                    "The figures show the loop works, not real-world accuracy.</p>", unsafe_allow_html=True)
    with top_r:
        seed = st.selectbox("Scene", [100, 101, 102, 103, 104, 105], format_func=lambda x: f"Scene {x}", key="seed")
    s = get_scene(seed)
    det, ds, cs_, fs = s["det"], s["det_scores"], s["cause_scores"], s["fc_scores"]
    st.markdown(stats([
        (len(det["alerts"]), f"alerts, {sum(a['area_ha'] for a in det['alerts']):.0f} ha of clearing"),
        (f"{ds['f1']:.2f}", "detection F1 score"),
        (f"{cs_['correct']} of {cs_['total']}", "clearings given the right cause"),
        (f"{fs['capture']:.0%}", "of next year's clearing in the top 15% (random 15%)"),
    ]), unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["1. Detect clearing", "2. Forecast next year", "3. Verify in the field"])

    with t1:
        c1, c2 = st.columns([1.25, 1], gap="large")
        df = pd.DataFrame(det["alerts"])[["id", "cause", "area_ha", "confidence"]]
        df["cause"] = df["cause"].str.capitalize()
        with c2:
            st.subheader("Alerts")
            st.caption("Select an alert to see the message a ranger receives.")
            ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                              key=f"alerts_{seed}", column_config={
                                  "id": st.column_config.NumberColumn("Alert", format="#%d"),
                                  "cause": st.column_config.TextColumn("Likely cause"),
                                  "area_ha": st.column_config.NumberColumn("Hectares", format="%.1f"),
                                  "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1,
                                                                                format="%.2f")})
            rows = ev.selection.rows if ev is not None and ev.selection else []
            a = det["alerts"][rows[0] if rows else 0]
            st.markdown(f'<div class="sms"><small>SMS to field team</small>{alerts.detection_message(a)}</div>',
                        unsafe_allow_html=True)
        with c1:
            st.image(detect_image(s, a["id"]), width="stretch")
            st.markdown(legend([(CAUSES[k].capitalize(), CAUSE_RGB[k]) for k in (1, 2, 3, 4)] + [("Cloud, masked", (225, 228, 224))]),
                        unsafe_allow_html=True)

    with t2:
        check = "Check last year's forecast"
        mode = st.segmented_control("Forecast", [check, f"Watch list for year {YEARS}"], default=check,
                                    key=f"fcmode_{seed}", label_visibility="collapsed") or check
        checking = mode == check
        if checking:
            p, valid, watch = s["p"], s["valid"], s["watch"]
        else:
            p, valid, watch = trained["model"].predict_proba(s["Xn"])[:, 1], s["valid_n"], s["next_watch"]
        c1, c2 = st.columns([1.25, 1], gap="large")
        with c1:
            st.image(forecast_image(s, p, valid, watch, s["y"].reshape(fc.N, fc.N) if checking else None), width="stretch")
            items = [("Risk of clearing, darker is higher", RISK)]
            if checking:
                items += [("Watch cell that was cleared", LOSS), ("Watch cell that was not", (255, 255, 255)),
                          ("× cell actually cleared", INK_RGB)]
            else:
                items += [("Watch cell", (255, 255, 255))]
            st.markdown(legend(items), unsafe_allow_html=True)
        with c2:
            st.subheader("Watch list")
            st.caption("The ten 300 m forest cells most likely to be cleared next, each with a plain reason. "
                       + ("Made from data up to the year before, then checked." if checking else "Where to send monitors next."))
            wdf = pd.DataFrame([{"#": i, "Cell": w["cell"], "Risk": w["risk"], "Why": w["reason"].capitalize(),
                                 **({"Cleared?": w["hit"]} if checking else {})} for i, w in enumerate(watch, start=1)])
            st.dataframe(wdf, hide_index=True, width="stretch", column_config={
                "#": st.column_config.NumberColumn(width="small"),
                "Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
            if checking:
                hits = sum(w["hit"] for w in watch)
                st.markdown(f'<div class="note warn">{hits} of the 10 watch cells were cleared; ranking score (AUC) {fs["auc"]:.2f}. '
                            "The forecast is weakest on practice scenes. On real data it catches 54% in its top 15%.</div>",
                            unsafe_allow_html=True)

    with t3:
        key = f"replies_{seed}"
        if key not in st.session_state:
            st.session_state[key] = pipeline.collect_replies(s, seed)
        replies = st.session_state[key]
        c1, c2 = st.columns([1.25, 1], gap="large")
        with c1:
            st.subheader("Replies from monitors")
            st.caption("Each watch cell went to a monitor. Replies are simulated (right 90% of the time). Change any to see the effect.")
            for i, r in enumerate(replies):
                a, b, c = st.columns([0.7, 2.4, 1.1], vertical_alignment="center")
                a.markdown(f'<div class="cell">{r["cell"]}</div>', unsafe_allow_html=True)
                b.markdown(f'<div class="reason">{r["reason"].capitalize()}</div>', unsafe_allow_html=True)
                with c:
                    r["reply"] = st.segmented_control("Reply", ["YES", "NO"], default=r["reply"], key=f"{key}_{i}",
                                                      label_visibility="collapsed") or r["reply"]
            with st.expander("The message monitors receive"):
                st.markdown(f'<div class="sms"><small>SMS to monitor</small>{alerts.watch_message(replies[0])}</div>',
                            unsafe_allow_html=True)
        with c2:
            yes = sum(r["reply"] == "YES" for r in replies)
            agree = np.mean([(r["reply"] == "YES") == bool(r["hit"]) for r in replies])
            st.subheader("Learn from the replies")
            st.markdown(stats([(f"{len(replies)}/{len(replies)}", "answered"), (yes, "said YES"),
                               (f"{agree:.0%}", "match what happened")]), unsafe_allow_html=True)
            if st.button("Retrain the forecast with these replies", type="primary", width="stretch"):
                with st.spinner("Retraining..."):
                    st.session_state[f"retrained_{seed}"] = pipeline.retrain_with_replies(trained, s, replies)
            rt = st.session_state.get(f"retrained_{seed}")
            if rt:
                before = [w["cell"] for w in s["next_watch"]]
                after = [w["cell"] for w in rt["next_watch"]]
                st.success(f"Retrained with {len(replies)} new labels. {len(set(after) - set(before))} of next year's "
                           "10 watch cells changed.")
                st.dataframe(pd.DataFrame({"Rank": range(1, 11), "Before": before, "After": after,
                                           "New cell": [c not in before for c in after]}),
                             hide_index=True, width="stretch")
            else:
                st.caption(f"Each reply counts {pipeline.REPLY_WEIGHT}× a normal training label. Retraining takes a few seconds.")


if view == "Study area":
    study_area()
else:
    practice()
