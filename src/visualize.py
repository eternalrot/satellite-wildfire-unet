"""Leaflet map (via Folium) with U-Net detections and FIRMS hotspots.

    python -m src.visualize --geojson out/pred.geojson --firms data/raw/portugal_centro/firms.csv \
        --out out/map.html
"""
import argparse
import json
from pathlib import Path

import folium
import pandas as pd


def build_map(geojson: dict, firms: pd.DataFrame | None = None) -> folium.Map:
    feats = geojson["features"]
    if feats:
        from shapely.geometry import shape
        minx, miny, maxx, maxy = shape(feats[0]["geometry"]).bounds
        center = [(miny + maxy) / 2, (minx + maxx) / 2]
    elif firms is not None and len(firms):
        center = [firms["latitude"].mean(), firms["longitude"].mean()]
    else:
        center = [39.5, -8.0]
    m = folium.Map(location=center, zoom_start=11, tiles="OpenStreetMap")
    folium.TileLayer("Esri.WorldImagery", name="Satellite").add_to(m)

    folium.GeoJson(geojson, name="U-Net detections",
                   style_function=lambda _: {"color": "#d62728", "weight": 2, "fillOpacity": 0.4},
                   tooltip=folium.GeoJsonTooltip(fields=["confidence"], aliases=["confidence"])
                   if feats and "confidence" in feats[0]["properties"] else None).add_to(m)
    if firms is not None:
        layer = folium.FeatureGroup(name="NASA FIRMS hotspots")
        for _, r in firms.iterrows():
            folium.CircleMarker([r["latitude"], r["longitude"]], radius=4, color="#ff7f0e",
                                fill=True, popup=str(r.get("acq_date", ""))).add_to(layer)
        layer.add_to(m)
    folium.LayerControl().add_to(m)
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--geojson", required=True)
    p.add_argument("--firms")
    p.add_argument("--out", default="map.html")
    args = p.parse_args()

    gj = json.loads(Path(args.geojson).read_text())
    firms = pd.read_csv(args.firms) if args.firms else None
    build_map(gj, firms).save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
