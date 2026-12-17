import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")


def _write_scene(root, name, day, size=512):
    from rasterio.transform import from_origin

    d = root / name
    d.mkdir(parents=True)
    tr = from_origin(600000.0, 4400000.0, 10, 10)
    rng = np.random.default_rng(0)
    for band in ["B02", "B03", "B04", "B08", "B11", "B12"]:
        with rasterio.open(d / f"{band}.tif", "w", driver="GTiff", height=size, width=size, count=1,
                           dtype="uint16", crs="EPSG:32629", transform=tr) as dst:
            dst.write(rng.integers(500, 3000, (size, size)).astype("uint16"), 1)
    (d / "date.txt").write_text(day)
    return tr


def test_single_region_split_keeps_fire_in_every_split_without_leakage(tmp_path, monkeypatch):
    from rasterio.warp import transform as warp_transform
    from src.data import build_dataset as bd

    raw, proc = tmp_path / "raw", tmp_path / "proc"
    region = "portugal_centro"
    tr = _write_scene(raw / region, "S2B_MSIL2A_20250707T0_N0511_R037_T29SPD_X", "2025-07-07")
    _write_scene(raw / region, "S2B_MSIL2A_20250712T0_N0511_R037_T29SPD_Y", "2025-07-12")
    # spread hotspots over the raster (UTM -> lon/lat), one per 64 px in a grid
    xs = [600000.0 + 10 * c for c in range(16, 512, 96)]
    ys = [4400000.0 - 10 * r for r in range(16, 512, 96)]
    pts = [(x, y) for x in xs for y in ys]
    lon, lat = warp_transform("EPSG:32629", "EPSG:4326", [p[0] for p in pts], [p[1] for p in pts])
    pd.DataFrame({"longitude": lon, "latitude": lat, "acq_date": "2025-07-07"}).to_csv(
        raw / region / "firms.csv", index=False)

    monkeypatch.setattr(bd, "RAW_DIR", raw)
    monkeypatch.setattr(bd, "PROCESSED_DIR", proc)
    bd.main(["--region", region, "--patch-size", "32", "--block-patches", "4", "--buffer-px", "3",
             "--neg-ratio", "0", "--label-mode", "firms"])

    fire = {s: 0 for s in ("train", "val", "test")}
    cells = {}
    for s in fire:
        for f in (proc / s).glob("*_X_*.npz"):
            ri, ci = map(int, f.stem.split("_")[-2:])
            cells[(ri, ci)] = s
            fire[s] += bool(np.load(f)["mask"].any())
    assert all(v > 0 for v in fire.values()), fire
    # no train patch may touch a val/test patch (side or corner)
    for (ri, ci), s in cells.items():
        if s == "train":
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    assert cells.get((ri + a, ci + b), "train") == "train"
    # same tile, other date -> same split for the same location
    other = {tuple(map(int, f.stem.split("_")[-2:])): s
             for s in fire for f in (proc / s).glob("*_Y_*.npz")}
    assert other == cells


def test_tile_split_puts_whole_tiles_in_one_split(tmp_path, monkeypatch):
    from rasterio.warp import transform as warp_transform
    from src.data import build_dataset as bd

    assert bd.assign_tiles({"A": 10, "B": 5, "C": 2, "D": 1}) == {
        "A": "train", "B": "val", "C": "test", "D": "train"}

    raw, proc = tmp_path / "raw", tmp_path / "proc"
    region = "portugal_centro"
    tiles = ["T29SPD", "T29SND", "T29TNE"]
    for i, t in enumerate(tiles):
        tr = _write_scene(raw / region, f"S2B_MSIL2A_2025070{i + 1}T0_N0511_R037_{t}_X", "2025-07-07")
    xs = [600000.0 + 10 * c for c in range(16, 512, 96)]
    ys = [4400000.0 - 10 * r for r in range(16, 512, 96)]
    pts = [(x, y) for x in xs for y in ys]
    lon, lat = warp_transform("EPSG:32629", "EPSG:4326", [p[0] for p in pts], [p[1] for p in pts])
    pd.DataFrame({"longitude": lon, "latitude": lat, "acq_date": "2025-07-07"}).to_csv(
        raw / region / "firms.csv", index=False)
    monkeypatch.setattr(bd, "RAW_DIR", raw)
    monkeypatch.setattr(bd, "PROCESSED_DIR", proc)
    bd.main(["--region", region, "--patch-size", "32", "--buffer-px", "3", "--neg-ratio", "0", "--label-mode", "firms"])

    seen = {}
    for s in ("train", "val", "test"):
        for f in (proc / s).glob("*.npz"):
            tile = bd.tile_of(f.name)
            assert seen.setdefault(tile, s) == s  # a tile never appears in two splits
    assert sorted(seen.values()) == ["test", "train", "val"]


def test_pick_per_tile_takes_best_n_of_each_tile():
    from types import SimpleNamespace as NS
    from src.data.sentinel import pick_per_tile

    items = [NS(id=f"S2A_MSIL2A_2025_N0511_R037_{t}_{i}") for i, t in
             enumerate(["T29SPD", "T29TNE", "T29SPD", "T29SPD", "T29TNE"])]
    got = [it.id.split("_")[5] for it in pick_per_tile(items, 2)]
    assert got.count("T29SPD") == 2 and got.count("T29TNE") == 2
    assert [it.id for it in pick_per_tile(items, 1)] == [items[0].id, items[1].id]


def test_refined_labels_extend_hotspot_boxes_along_the_burn_scar(tmp_path):
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp_transform
    from src.data.build_dataset import load_mask

    size, x0, y0 = 200, 600000.0, 4400000.0
    tr = from_origin(x0, y0, 10, 10)
    d = tmp_path / "scene"
    d.mkdir()
    b8 = np.full((size, size), 3000, "uint16")
    b12 = np.full((size, size), 500, "uint16")      # healthy: NBR ~ +0.7
    b8[60:100, 60:140], b12[60:100, 60:140] = 500, 3000  # burn scar: NBR ~ -0.7
    far = np.full((size, size), 1000, "uint16")
    for band, arr in {"B02": far, "B08": b8, "B12": b12}.items():
        with rasterio.open(d / f"{band}.tif", "w", driver="GTiff", height=size, width=size, count=1,
                           dtype="uint16", crs="EPSG:32629", transform=tr) as dst:
            dst.write(arr, 1)
    (d / "date.txt").write_text("2025-08-15")
    lon, lat = warp_transform("EPSG:32629", "EPSG:4326", [x0 + 100 * 10.0], [y0 - 80 * 10.0])
    firms = pd.DataFrame({"longitude": lon, "latitude": lat, "acq_date": ["2025-08-15"]})

    box, _ = load_mask(d, firms, 3, 2, "firms")
    ref, _ = load_mask(d, firms, 3, 2, "refined", near_px=80)
    assert box.sum() == 49
    assert ref.sum() > 20 * box.sum() and ref[box == 1].all()
    assert ref[60:100, 60:140].mean() > 0.95      # whole scar picked up
    assert ref[:50].sum() == 0                    # healthy land far from the scar stays 0


def test_dnbr_labels_mark_burn_scar_only_near_hotspots(tmp_path, monkeypatch):
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp_transform
    from src.data import build_dataset as bd

    size, x0, y0 = 160, 600000.0, 4400000.0
    tr = from_origin(x0, y0, 10, 10)

    def scene(name, day, burned):
        d = tmp_path / "raw" / "portugal_arganil" / name
        d.mkdir(parents=True)
        b8 = np.full((size, size), 3000, "uint16")
        b12 = np.full((size, size), 600, "uint16")
        if burned:
            b8[40:100, 40:120], b12[40:100, 40:120] = 600, 2500      # scar near the hotspot
            b8[140:158, 140:158], b12[140:158, 140:158] = 600, 2500  # change far from any hotspot
        for band, arr in {"B02": b8, "B08": b8, "B12": b12}.items():
            with rasterio.open(d / f"{band}.tif", "w", driver="GTiff", height=size, width=size, count=1,
                               dtype="uint16", crs="EPSG:32629", transform=tr) as dst:
                dst.write(arr, 1)
        (d / "date.txt").write_text(day)
        return d

    pre = scene("S2A_MSIL2A_20250810T0_N0511_R037_T29TNE_P", "2025-08-10", False)
    post = scene("S2A_MSIL2A_20250821T0_N0511_R037_T29TNE_Q", "2025-08-21", True)
    lon, lat = warp_transform("EPSG:32629", "EPSG:4326", [x0 + 80 * 10.0] * 40, [y0 - 70 * 10.0] * 40)
    firms = pd.DataFrame({"longitude": lon, "latitude": lat, "acq_date": ["2025-08-15"] * 40})

    assert bd.auto_fire_start(firms).isoformat() == "2025-08-15"
    mask, n_hot = bd.load_mask_dnbr(post, pre, firms, bd.auto_fire_start(firms), near_px=60)
    assert n_hot == 40
    assert mask[40:100, 40:120].mean() > 0.9      # scar near the hotspot is labelled
    assert mask[140:158, 140:158].sum() == 0      # same-size change far from any hotspot is not

    class A:  # pairing: post scene gets the pre scene, the pre scene is an all-zero negative
        fire_start = None
    scenes = [("portugal_arganil", pre, firms), ("portugal_arganil", post, firms)]
    kept = bd.prepare_dnbr_scenes(scenes, A)
    assert len(kept) == 2 and bd.DNBR_CTX[post][1] == pre and bd.DNBR_CTX[pre][0] == "pre"
