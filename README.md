# ForestWatch Sentinel

Satellite early warning for forest loss in Nigeria. It **detects** new clearing, **forecasts** where clearing is likely next, and sends a short alert to a field team who **verify** it on the ground. Their YES/NO replies become new training labels.

**Live dashboard: https://forestwa.streamlit.app/** · Results site: https://forestwatch-sentinel.vercel.app

## Check any forest

Open the [live dashboard](https://forestwa.streamlit.app/) (or run `streamlit run app.py`) and use **Check a forest**. Click any forest in Nigeria on the satellite map (or pick an example) and press **Check this area**. For a box about 22 km across it shows:

- forest in 2000 and how much has been cleared each year since (Hansen Global Forest Change),
- the ten 300 m patches most at risk of clearing next year, on a zoomable map with Google Maps links and a CSV download,
- a local back-test: how much of that area's 2024 clearing a forecast made from data up to 2023 would have caught,
- optionally, a Sentinel-2 satellite check of recent clearing (3 to 6 minutes).

The first check of a new area downloads data for 15 to 40 seconds; repeat checks are instant. The forecast model (`models/forecast_crossriver.pkl`, built by `train_forecast.py`) was trained on Cross River with labels up to 2023, so the 2024 back-test is out-of-time everywhere. Back-tests on the example forests: Oban 50%, Afi 64%, Omo 46%, Okomu 46%, Ise 39% of 2024 clearing caught in the top 15% of cells (random 15%).

Study area for Phase 2: the Oban forest belt in Cross River State (about 22 km × 22 km, 5.20–5.40°N, 8.45–8.65°E).

## Results on real data

Full write-up with maps: see the deployed results page (`web/`). Numbers come from `results/real_validation.json`.

| Part | Proposal target | Real-data result | Status |
|---|---|---|---|
| Forecast | top 15% of cells catch ≥ 40% of next year's clearing | **54%** mean (56%, 54%, 50% for 2022–2024); AUC 0.87; simple rule 50%, random 15% | met |
| Loss detection | precision and recall ≥ 0.80 vs Hansen | NDVI rule: precision 0.33, recall 0.11. Learned detector with shortwave-infrared (trained on Okomu, Afi, Omo and Ise; threshold chosen by holding out each training forest; tested on unseen Oban): **precision 0.66**, recall 0.20, F1 0.31; 211 of 391 alerts land on real clearing and 122 of 362 clearings (0.5 ha+) are found. The NDVI rule on the same images: precision 0.14, F1 0.12 | not met |
| Cause labels | ≥ 80% correct | not testable yet: no real cause labels | needs field data |
| Field loop | ≥ 70% of alerts answered in 7 days | Phase 3 pilot | pending |

The forecast is held out in space and time: trained on Cross River forest outside the study area (label years 2010–2021), tested inside it on 2022–2024. A simple "near recent clearing" rule scores only a few points lower, so most of the skill comes from clearing spreading from earlier clearing.

## Layout

```
forestwatch/
  sim.py        practice scenes (synthetic 6 km reserve)
  detect.py     loss detection + rule-based cause labels
  forecast.py   cell forecast on practice scenes
  alerts.py     field messages and simulated replies
  pipeline.py   end-to-end practice run + retrain on replies
  data.py       real data: Hansen GFC + Sentinel-2 composites (cached in data/)
  validate.py   Phase 2 experiments on real data
  anywhere.py   "Check a forest": Hansen data, back-test and forecast for any area
  detect_ml.py  learned detection from red, NIR and shortwave-infrared composites
models/         trained forecast model used by the app
train_forecast.py  rebuilds models/forecast_crossriver.pkl
validate_detection.py  trains the learned detector on Okomu, Afi, Omo and Ise, tests on Oban -> results/detection_ml.*
app.py          Streamlit dashboard: check any forest, study-area results, practice loop
run_demo.py     command-line practice run
validate_real.py  real-data validation -> results/
build_site.py   builds the static results page in web/
```

## Run

```bash
pip install -r requirements.txt
python validate_real.py   # first run downloads ~60 MB of Hansen and Sentinel-2 data (about 10 min)
streamlit run app.py      # dashboard (?view=study or ?view=practice open the other views)
python build_site.py      # refresh web/ from results/
```

## Data

- Sentinel-2 L2A (ESA Copernicus), via the Earth Search STAC catalogue on AWS. No login needed.
- Hansen/UMD/Google/USGS/NASA Global Forest Change v1.12. No login needed.

Exact locations of suspected illegal clearing are sensitive: live alerts go only to named forestry officers and trusted monitors, never to a public map.
