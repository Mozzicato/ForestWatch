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

from forestwatch import alerts, anywhere, data as fwdata, detect_ml, forecast as fc, pipeline, validate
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
left, right = st.columns([2, 3], vertical_alignment="center")
left.markdown('<div class="mark">ForestWatch Sentinel</div>', unsafe_allow_html=True)
with right:
    VIEWS = {"check": "Check a forest", "study": "Study area results", "practice": "Practice forest"}
    start = VIEWS.get(st.query_params.get("view"), "Check a forest")
    view = st.segmented_control("View", list(VIEWS.values()), default=start,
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


# =============== CHECK A FOREST (any area) ===============
@st.cache_resource(show_spinner=False)
def forecast_model():
    return anywhere.load_model()


def _data_url(im):
    import base64
    import io

    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False, max_entries=24)
def run_check(lat, lon):
    res = anywhere.analyse(lat, lon, forecast_model())
    loss, risk, bounds = anywhere.overlays(res)
    res.pop("hansen")  # keep the cache small
    return res, dict(loss=_data_url(loss), risk=_data_url(risk), bounds=bounds)


@st.cache_resource
def load_detector():
    path = ROOT / "models" / "detector.pkl"
    return pickle.loads(path.read_bytes()) if path.exists() else None


@st.cache_data(show_spinner=False, max_entries=8)
def run_satellite(lat, lon):
    w, s, e, n = anywhere.box_around(lat, lon)
    area = fwdata.Area(f"pt{lat:.3f}_{lon:.3f}", w, s, e, n)
    h = fwdata.sub_area(anywhere.hansen_box(w - anywhere.PAD, s - anywhere.PAD, e + anywhere.PAD, n + anywhere.PAD), None, area)
    detector = load_detector()
    if detector is not None:
        dt = detect_ml.detect_area(detector, area, h)
    else:
        dt = validate.detection_experiment(area=area, hansen=h, max_scenes=8, log=lambda *_: None)
    c = dt["cur"]
    img = np.stack([c["red"] * 0.92 / 0.25 + 0.08, c["nir"] * 0.55 / 0.45 + c["red"] * 0.38 / 0.25 + 0.08,
                    c["red"] * 0.38 / 0.25 + 0.05], -1)
    img = (np.clip(np.nan_to_num(img), 0, 1) * 255).astype(np.uint8)
    pred = dt["det"]["loss"] & dt["valid"]
    img[dt["truth"]] = LOSS
    img[pred] = DETECT
    step = 2
    small = Image.fromarray(img).resize((img.shape[1] // step, img.shape[0] // step), Image.NEAREST)
    return dict(pixel=dt["pixel"], patch=dt["patch"], alerts=len(dt["det"]["alerts"]),
                area_ha=float(sum(a["area_ha"] for a in dt["det"]["alerts"])), scenes=(len(dt["base"]["scenes"]), len(dt["cur"]["scenes"]))), small


ESRI_IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def _set_example():
    name = st.session_state.get("example")
    if name in anywhere.EXAMPLES:
        st.session_state.lat, st.session_state.lon = anywhere.EXAMPLES[name]


def check_forest():
    import folium
    from streamlit_folium import st_folium

    st.session_state.setdefault("lat", 6.85)
    st.session_state.setdefault("lon", 4.40)
    st.title("Check a forest")
    st.markdown('<p class="sub">Click any forest in Nigeria on the map, or pick an example, then press <b>Check this area</b>. '
                "ForestWatch looks at a box about 22 km across: how much forest it had, how much has been cleared each year, "
                "and which 300 m patches are most at risk next.</p>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.45, 1], gap="large")
    with c1:
        lat0, lon0 = st.session_state.lat, st.session_state.lon
        m = folium.Map(location=[lat0, lon0], zoom_start=9, tiles=None, control_scale=True)
        folium.TileLayer(ESRI_IMAGERY, attr="Esri World Imagery", name="Satellite").add_to(m)
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri", name="Places", overlay=True).add_to(m)
        w, s, e, n = anywhere.box_around(lat0, lon0)
        folium.Rectangle([[s, w], [n, e]], color="#f2c230", weight=3, fill=True, fill_opacity=0.08,
                         tooltip="Area to check").add_to(m)
        out = st_folium(m, height=470, use_container_width=True, returned_objects=["last_clicked"], key="picker")
        click = (out or {}).get("last_clicked")
        if click:
            pt = (round(click["lat"], 4), round(click["lng"], 4))
            if pt != st.session_state.get("last_click"):
                st.session_state.last_click = pt
                st.session_state.lat, st.session_state.lon = pt
                st.rerun()
        st.caption("Satellite background: Esri World Imagery. The yellow box is the area that will be checked.")
    with c2:
        st.selectbox("Example forests", ["Choose an example…"] + list(anywhere.EXAMPLES), key="example", on_change=_set_example)
        a, b = st.columns(2)
        a.number_input("Latitude (°N)", min_value=0.1, max_value=20.0, step=0.01, format="%.4f", key="lat")
        b.number_input("Longitude (°E)", min_value=0.1, max_value=20.0, step=0.01, format="%.4f", key="lon")
        lat, lon = float(st.session_state.lat), float(st.session_state.lon)
        wN, sN, eN, nN = anywhere.NIGERIA
        if not (wN <= lon <= eN and sN <= lat <= nN):
            st.warning("This point is outside Nigeria. The check still runs, but the forecast was trained on Nigerian rainforest.")
        go = st.button("Check this area", type="primary", width="stretch")
        st.caption("The first check of a new area downloads Hansen forest-loss data and takes about 20 to 40 seconds. "
                   "Areas checked before load instantly.")
        if go:
            with st.spinner("Downloading forest-loss data and running the forecast…"):
                try:
                    run_check(round(lat, 4), round(lon, 4))
                    st.session_state.checked = (round(lat, 4), round(lon, 4))
                except Exception as err:  # network or data errors: tell the user what to do
                    st.error(f"Could not load data for this area: {err}. Check the internet connection and try again.")
        recent = st.session_state.get("checked")
        if recent:
            st.markdown(f'<div class="note">Showing results for {recent[0]:.4f}°N, {recent[1]:.4f}°E below.</div>',
                        unsafe_allow_html=True)

    checked = st.session_state.get("checked")
    if not checked:
        st.info("Pick an area and press **Check this area** to see its results here.")
        return
    res, layers = run_check(*checked)
    import folium
    from streamlit_folium import st_folium
    lat, lon = checked
    st.divider()
    st.header(f"Around {lat:.3f}°N, {lon:.3f}°E")
    if res["forest_share"] < 0.05:
        st.warning(f"Very little forest here: only {res['forest_share']:.0%} of this box had 30% or more tree cover in 2000, "
                   "so there is little to forecast. Try clicking closer to a forest (dark green on the map).")
    yearly = res["yearly"]
    recent5 = yearly[-5:].sum()
    share = res["lost"] / res["forest_2000"] if res["forest_2000"] else 0
    back = res["back"]
    st.markdown(stats([
        (f"{res['forest_2000']:,.0f} ha", "forest in 2000 (30%+ tree cover)"),
        (f"{res['lost']:,.0f} ha", f"cleared 2001 to {anywhere.LAST}, {share:.0%} of that forest"),
        (f"{yearly[-1]:,.0f} ha", f"cleared in {anywhere.LAST} alone"),
        ((f"{back['model']['capture']:.0%}" if back else "–"),
         f"of {anywhere.LAST} clearing caught by last year's forecast here (random 15%)" if back else "not enough recent clearing to test the forecast here"),
    ]), unsafe_allow_html=True)

    d1, d2 = st.columns([1.2, 1], gap="large")
    with d1:
        rm = folium.Map(location=[lat, lon], zoom_start=11.5, zoom_snap=0.25, tiles=None, control_scale=True)
        folium.TileLayer(ESRI_IMAGERY, attr="Esri World Imagery", name="Satellite").add_to(rm)
        folium.raster_layers.ImageOverlay(layers["loss"], bounds=layers["bounds"], name="Clearing since 2001",
                                          interactive=False).add_to(rm)
        folium.raster_layers.ImageOverlay(layers["risk"], bounds=layers["bounds"], name=f"Risk for {anywhere.LAST + 1}",
                                          interactive=False).add_to(rm)
        w, s, e, n = res["bbox"]
        folium.Rectangle([[s, w], [n, e]], color="#ffffff", weight=1.5, fill=False, dash_array="6 6").add_to(rm)
        marks = folium.FeatureGroup(name="Watch list").add_to(rm)
        for wc in res["watch"]:
            gm = f"https://www.google.com/maps?q={wc['lat']:.5f},{wc['lon']:.5f}"
            folium.Marker(
                [wc["lat"], wc["lon"]],
                icon=folium.DivIcon(html=f'<div style="width:24px;height:24px;border-radius:12px;background:#fff;'
                                         f'color:#15211b;font:700 12px/24px Archivo,sans-serif;text-align:center;'
                                         f'box-shadow:0 1px 4px rgba(0,0,0,.5)">{wc["rank"]}</div>', icon_size=(24, 24), icon_anchor=(12, 12)),
                tooltip=f"#{wc['rank']}: {wc['reason']}",
                popup=folium.Popup(f"<b>Watch patch #{wc['rank']}</b><br>{wc['reason']}<br>Risk {wc['risk']:.2f}<br>"
                                   f"{wc['lat']:.4f}, {wc['lon']:.4f}<br><a href='{gm}' target='_blank'>Open in Google Maps</a>",
                                   max_width=240),
            ).add_to(marks)
        folium.LayerControl(collapsed=False).add_to(rm)
        st_folium(rm, height=560, use_container_width=True, returned_objects=[], key=f"result_{lat}_{lon}")
        st.markdown(legend([(f"Cleared before {anywhere.LAST - 4}", (176, 150, 120)),
                            (f"Cleared {anywhere.LAST - 4} to {anywhere.LAST - 1}", (214, 128, 52)),
                            (f"Cleared in {anywhere.LAST}", LOSS), (f"Highest-risk 15% for {anywhere.LAST + 1}", RISK),
                            ("Numbered: watch list", (255, 255, 255))]), unsafe_allow_html=True)
        st.caption("Zoom and drag the map. Click a number for details. Use the box at the top right to turn layers on and off.")
    with d2:
        st.subheader(f"Watch list for {anywhere.LAST + 1}")
        st.caption("The ten forest patches (about 300 m, at least 600 m apart) most likely to be cleared next. "
                   "Open one in Google Maps to plan a visit.")
        if res["watch"]:
            wdf = pd.DataFrame([{"#": wc["rank"], "Risk": wc["risk"], "Why": wc["reason"],
                                 "Latitude": round(wc["lat"], 5), "Longitude": round(wc["lon"], 5),
                                 "Map": f"https://www.google.com/maps?q={wc['lat']:.5f},{wc['lon']:.5f}"} for wc in res["watch"]])
            st.dataframe(wdf.drop(columns=["Latitude", "Longitude"]), hide_index=True, width="stretch", column_config={
                "#": st.column_config.NumberColumn(width="small"),
                "Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Map": st.column_config.LinkColumn("Open", display_text="Map")})
            st.download_button("Download watch list (CSV)", wdf.drop(columns=["Map"]).to_csv(index=False),
                               file_name=f"forestwatch_{lat:.3f}N_{lon:.3f}E.csv", mime="text/csv")
        else:
            st.write("No forest cells left to rank in this box.")
        if back:
            st.markdown(f'<div class="note">How much to trust it here: a forecast made from data up to {anywhere.LAST - 1} '
                        f'would have caught <b>{back["model"]["capture"]:.0%}</b> of the {anywhere.LAST} clearing in its top 15% '
                        f'of cells (random picking 15%, simple "near recent clearing" rule {back["rule"]["capture"]:.0%}), '
                        f'and {back["model"]["watch_hits"]} of its top 10 cells were cleared.</div>', unsafe_allow_html=True)
        st.caption("The model was trained on Cross River rainforest. Risk is a ranking for planning visits, not proof of an offence.")

    st.subheader("Clearing year by year")
    hist = pd.DataFrame({"Year": [str(y) for y in range(2001, anywhere.LAST + 1)], "Hectares cleared": yearly})
    st.bar_chart(hist, x="Year", y="Hectares cleared", color=CANOPY, height=230)
    st.caption(f"Last five years: {recent5:,.0f} ha. Source: Hansen Global Forest Change v1.12 (University of Maryland), 30 m.")

    with st.expander("Check with satellite images (slower, about 3 to 6 minutes)"):
        st.write("Compares Sentinel-2 images from the 2022/23 and 2024/25 dry seasons to find clearing directly, "
                 "using a model trained on other Nigerian forests, and checks the result against Hansen's 2024 loss. "
                 "Most of what it flags is real clearing, but it misses a lot of small clearings.")
        if st.button("Run the satellite check", key="sat"):
            with st.spinner("Downloading and comparing Sentinel-2 images…"):
                try:
                    run_satellite(lat, lon)
                    st.session_state.sat_done = checked
                except Exception as err:
                    st.error(f"Satellite check failed: {err}. Try again later; the image service may be busy.")
        if st.session_state.get("sat_done") == checked:
            sat, simg = run_satellite(lat, lon)
            g1, g2 = st.columns([1.3, 1], gap="large")
            g1.image(simg, width="stretch")
            with g2:
                st.markdown(legend([("Found by ForestWatch", DETECT), ("Clearing in 2024 (Hansen)", LOSS)]), unsafe_allow_html=True)
                st.markdown(stats([(sat["alerts"], f"clearings found, {sat['area_ha']:,.0f} ha"),
                                   (f"{sat['patch']['true_found']} of {sat['patch']['true_patches']}", "Hansen 2024 clearings (0.5 ha+) found"),
                                   (f"{sat['pixel']['precision']:.0%}", "of what was found is real 2024 clearing")]).replace("--n:3", "--n:1"),
                        unsafe_allow_html=True)


if view == "Check a forest":
    check_forest()
elif view == "Study area results":
    study_area()
else:
    practice()
