"""Leaflet map (via Folium) with U-Net detections and FIRMS hotspots.

    python -m src.visualize --geojson out/pred.geojson --firms data/raw/portugal_centro/firms.csv \
        --out out/map.html
"""
import argparse
import json
from pathlib import Path

import folium
import pandas as pd


def build_map(geojson: dict, firms: pd.DataFrame | None = None, until: str | None = None,
              since: str | None = None) -> folium.Map:
    """Satellite basemap, FIRMS hotspots as small dots underneath, U-Net polygons on top.

    until/since ("YYYY-MM-DD") limit hotspots to the dates the scene can actually show.
    """
    feats = geojson["features"]
    if feats:
        from shapely.geometry import shape
        from shapely.ops import unary_union
        minx, miny, maxx, maxy = unary_union([shape(f["geometry"]) for f in feats]).bounds
        center = [(miny + maxy) / 2, (minx + maxx) / 2]
    elif firms is not None and len(firms):
        center = [firms["latitude"].mean(), firms["longitude"].mean()]
    else:
        center = [39.5, -8.0]
    m = folium.Map(location=center, zoom_start=11, tiles=None)
    folium.TileLayer("Esri.WorldImagery", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

    if firms is not None and len(firms):
        f = firms
        if until:
            f = f[f["acq_date"] <= until]
        if since:
            f = f[f["acq_date"] >= since]
        layer = folium.FeatureGroup(name=f"NASA FIRMS hotspots ({len(f)})", show=True)
        for _, r in f.iterrows():
            folium.CircleMarker([r["latitude"], r["longitude"]], radius=2, weight=0,
                                fill=True, fill_color="#ffbf00", fill_opacity=0.6,
                                tooltip=str(r.get("acq_date", ""))).add_to(layer)
        layer.add_to(m)

    folium.GeoJson(geojson, name=f"U-Net burned area ({len(feats)} polygons)",
                   style_function=lambda _: {"color": "#ff1a1a", "weight": 1.5,
                                             "fillColor": "#ff1a1a", "fillOpacity": 0.45},
                   tooltip=folium.GeoJsonTooltip(fields=["confidence"], aliases=["confidence"])
                   if feats and "confidence" in feats[0]["properties"] else None).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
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
