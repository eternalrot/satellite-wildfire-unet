# 🔥 Satellite Wildfire Detection with U-Net

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
[![CI](https://github.com/eternalrot/satellite-wildfire-unet/actions/workflows/ci.yml/badge.svg)](https://github.com/eternalrot/satellite-wildfire-unet/actions)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-in%20development-orange)

Pixel-level wildfire segmentation from **Sentinel-2** multispectral imagery using a **U-Net**, with an interactive web map that overlays the detections on **NASA FIRMS** hotspots.

> Student project: one region (central Portugal, August 2025 fires). Results and limitations are in [Results](#results).

---

## Overview

Given a Sentinel-2 scene of a region, the model outputs a binary mask marking active fires and burned areas. A FastAPI service exposes this as GeoJSON, and a Folium/Leaflet map visualizes it.

```
 NASA FIRMS ──┐
              ├─► match by location + date (±1–2 days) ─► 256×256 patches + masks
 Sentinel-2 ──┘                                                   │
                                                                   ▼
          Folium map ◄── FastAPI (bbox + date → GeoJSON) ◄── U-Net (PyTorch)
```

## Why ML instead of a threshold?

Simple index thresholds (e.g. NBR) are easily fooled by clouds, smoke, sun glint, and hot bare ground. A U-Net learns spectral **and** spatial patterns across bands, which helps separate real fires from these false positives. A plain NBR threshold is used as the **baseline** for comparison.

## Pipeline

| Step | Description |
|------|-------------|
| **1. Collect** | FIRMS API (lat/lon, date, confidence, FRP) + Sentinel-2 from Copernicus Data Space. SWIR bands B11/B12 are the most informative for heat and burn scars. |
| **2. Build dataset** | Match hotspots to scenes (±1–2 days), cut 256×256 patches, generate masks from buffered hotspots and from NBR = (B8 − B12) / (B8 + B12). Split **by region**, not randomly, to avoid leakage. |
| **3. Train** | U-Net, input bands B2, B3, B4, B8, B11, B12 → binary mask. Loss: Dice + BCE. Augmentations: flips, rotations, brightness shifts. |
| **4. Evaluate** | IoU, Dice/F1, precision, recall on held-out regions, compared to the NBR baseline. |
| **5. Serve** | FastAPI endpoint + Folium/Leaflet map. |

## Tech Stack

| Area | Tools |
|------|-------|
| Deep learning | PyTorch, segmentation-models-pytorch |
| Geodata | rasterio, geopandas, shapely, pyproj |
| Data handling | numpy, pandas, scikit-learn |
| Data sources | FIRMS API, Copernicus Data Space (sentinelsat / openEO) |
| Backend | FastAPI |
| Visualization | Folium, Matplotlib |
| Experiment tracking | Weights & Biases or MLflow |
| DevOps | Docker, GitHub Actions, pytest |

## Project Structure

```
satellite-wildfire-unet/
├── data/                 # raw and processed data (git-ignored)
├── notebooks/            # exploration and visualization
├── src/
│   ├── config.py         # regions, bands, paths
│   ├── data/             # firms.py, sentinel.py, synthetic.py, preprocess.py, build_dataset.py, dataset.py
│   ├── models/           # unet.py, losses.py
│   ├── inference.py      # tiled prediction, mask -> GeoJSON
│   ├── predict.py        # CLI: scene -> GeoJSON + map
│   ├── visualize.py      # Folium map
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── baseline_nbr.py
├── api/                  # FastAPI app
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone https://github.com/eternalrot/satellite-wildfire-unet.git
cd satellite-wildfire-unet

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set your NASA FIRMS key ([get one here](https://firms.modaps.eosdis.nasa.gov/api/map_key/)):

```bash
export FIRMS_MAP_KEY="your_firms_key"
```

## Usage

**1. Download and prepare data**

```bash
python -m src.data.firms --region portugal_centro --start 2025-07-01 --end 2025-09-30
export CDSE_S3_ACCESS_KEY=... CDSE_S3_SECRET_KEY=...   # Copernicus S3 keys
python -m src.data.sentinel --region portugal_arganil --date 2025-08-09   # pre-fire scenes
python -m src.data.sentinel --region portugal_arganil --date 2025-08-21   # post-fire scenes
# one region only: split by spatial blocks (70/15/15), fire blocks spread over all splits
python -m src.data.build_dataset --region portugal_centro --patch-size 256 --buffer-px 25
```

**2. Train**

```bash
python -m src.train --encoder resnet34 --epochs 50 --batch-size 16
```

**3. Evaluate against the NBR baseline**

```bash
python -m src.evaluate --checkpoint checkpoints/best.pt --split test
python -m src.baseline_nbr --split test
```

**4. Predict on a scene and build the map**

```bash
python -m src.predict --scene data/raw/portugal_centro/<scene_id> \
    --checkpoint checkpoints/best.pt --out out/pred.geojson \
    --map out/map.html --firms data/raw/portugal_centro/firms.csv
```

**Smoke test without real data** (synthetic patches, checks that the code runs end to end):

```bash
python -m src.data.synthetic --n-train 200
python -m src.train --epochs 5 --no-pretrained
```

**5. Run the API**

```bash
# which checkpoint to serve (defaults: checkpoints/best.pt, resnet18, 0.5)
export MODEL_PATH=checkpoints/resnet18.pt MODEL_ENCODER=resnet18 MODEL_THRESHOLD=0.4
uvicorn api.main:app --reload
```

Interactive docs: http://localhost:8000/docs

| Endpoint | What it does |
|----------|--------------|
| `GET /health` | status and whether the checkpoint was found |
| `GET /scenes` | scenes already downloaded to `data/raw` |
| `POST /predict/scene` | predict on a downloaded scene, no credentials needed |
| `POST /predict` | find the Sentinel-2 scene for a bbox and date, download the crop (CDSE S3 keys), predict |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"bbox": [-8.0, 40.1, -7.7, 40.3], "date": "2025-08-23", "threshold": 0.4}'

curl -X POST http://localhost:8000/predict/scene \
  -H "Content-Type: application/json" \
  -d '{"scene": "portugal_arganil/S2A_MSIL2A_20250823T112131_N0511_R037_T29TNE_20250823T162957"}'
```

The bbox is limited to 0.5 square degrees so a CPU request finishes in minutes. Downloaded crops are cached in `data/api_cache/`.

Example response:

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {"confidence": 0.93},
      "geometry": {"type": "Polygon", "coordinates": [[[-8.01, 39.71], [-8.00, 39.71], [-8.00, 39.72], [-8.01, 39.72], [-8.01, 39.71]]]}
    }
  ]
}
```

**6. Docker**

```bash
docker build -t wildfire-unet .
docker run -p 8000:8000 wildfire-unet
```

## Model

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",   # optional transfer learning
    in_channels=6,                # B2, B3, B4, B8, B11, B12
    classes=1,
)
```

## Results

Single region `portugal_arganil` (central Portugal, Aug 2025 fires), labels from `--label-mode dnbr`, spatial block split, U-Net with a ResNet-18 encoder trained 30 epochs on CPU. Thresholds for both methods are tuned on the validation split, metrics are pixel-level on the test split.

| Method | IoU | Dice / F1 | Precision | Recall |
|--------|-----|-----------|-----------|--------|
| NBR threshold (baseline, t = 0.225) | 0.050 | 0.096 | 0.050 | 0.9995 |
| U-Net, ResNet-18, run 1 (t = 0.65) | **0.138** | **0.243** | 0.333 | **0.192** |
| U-Net, ResNet-18, run 2 (t = 0.70) | 0.106 | 0.192 | **0.376** | 0.129 |
| U-Net, ResNet-34, 128 px crops (t = 0.70) | 0.026 | 0.050 | 0.105 | 0.033 |

The tuned NBR threshold ends up marking almost the whole test area as burned (precision = the share of burned pixels in test), so a single-image NBR cut cannot separate fresh burn scars from dry summer vegetation here. The ResNet-18 U-Net is 2–2.7× better than the baseline in IoU, with much higher precision but low recall: it finds the dark burn scars and leaves out many labelled pixels. Two identical ResNet-18 runs differ by 0.03 IoU, and the larger ResNet-34 reached a similar validation score but collapsed on test, so with this little fire data the results vary a lot between runs and the model overfits to the validation fires.

![Test patches: true colour, SWIR false colour, dNBR label, U-Net probability](docs/pred.jpg)

**Limitations.** One region and one fire season, a small number of distinct fires, labels derived automatically from dNBR and FIRMS (no manual annotation), CPU-only training. Cloudy patches still produce false positives.

## Challenges

- **Class imbalance**: fire is under 1% of pixels → Dice + BCE loss.
- **Noisy labels**: FIRMS accuracy is ~375 m–1 km vs. 10–20 m Sentinel-2 pixels, and a square around a hotspot covers only part of a burn scar. `build_dataset --label-mode` therefore offers three label sources: `dnbr` (default, recommended: burn scar = dNBR > 0.27 between a pre-fire and a post-fire scene of the same tile, kept within 3 km of a FIRMS hotspot detected during the fires), `refined` (hotspot squares + single-image NBR near hotspots) and `firms` (squares only). With `dnbr` the label uses the pre-fire image, but the model only sees the post-fire scene, so the task is to recognise a burn scar without the "before" picture, and the single-image NBR threshold is a fair baseline. Pre-fire scenes stay in the dataset as all-zero negatives.
- **Clouds and date mismatch** between hotspots and acquisitions.
- **Data size**: the study is limited to one or two regions (e.g. Portugal, Greece, or California fire seasons).

## Roadmap

- [x] Project skeleton, config, tests, CI
- [x] FIRMS download script
- [x] Sentinel-2 search + S3 download (written, **untested** against CDSE)
- [x] Dataset builder (patches, masks, region-based split) - untested on real data
- [x] NBR baseline
- [x] U-Net training loop with Dice + BCE - untested on real data
- [x] Evaluation on real data (single region, see Results)
- [x] FastAPI `/predict` (bbox + date → scene download → U-Net → GeoJSON) and `/predict/scene`
- [x] Folium map with FIRMS overlay
- [x] Docker + GitHub Actions CI
- [ ] Pretrained encoder comparison (ResNet / EfficientNet)
- [ ] U-Net vs. patch-level classifier

## Data Sources

- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/)
- [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) (Sentinel-2)

## License

This project is licensed under the MIT License.

## Author

**Pavlo Budko** — [@eternalrot](https://github.com/eternalrot)
