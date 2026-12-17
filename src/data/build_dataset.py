"""Turn raw FIRMS + Sentinel-2 data into 256x256 .npz patches.

Expected raw layout (produced by firms.py and sentinel.py):
    data/raw/<region>/firms.csv
    data/raw/<region>/<scene_id>/{B02,B03,B04,B08,B11,B12}.tif   (same 10 m grid)
    data/raw/<region>/<scene_id>/date.txt                        (YYYY-MM-DD)

Output: data/processed/<split>/<region>_<scene>_<row>_<col>.npz

Two ways to split:
  * default: every region goes to the split set in config.REGIONS (needs several regions)
  * --region NAME: one region only. With 3+ Sentinel-2 tiles the split is BY TILE (see
    assign_tiles): the tile with the most fire goes to train, the next to val, the next to
    test, the rest to train - whole tiles are far apart, and all dates of a tile stay
    together. With fewer tiles it falls back to BLOCKS (--split-mode block).
    Block mode: the grid of each Sentinel-2
    tile is cut into blocks of block_patches x block_patches patches. Blocks that contain
    fire and blocks that do not are each shuffled and dealt 70/15/15 into train/val/test,
    so every split gets fire even if one big fire dominates the region. Patches on the
    edge of a val/test block that touches a block of another split are dropped (a gap of
    one patch), and all dates of the same tile share the same block assignment, so
    neighbouring pixels and repeat observations never leak across splits.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import rasterio

from src.config import BANDS, PATCH_SIZE, PROCESSED_DIR, RAW_DIR, REGIONS
from src.data.preprocess import hotspot_mask, nbr

TILE_RE = re.compile(r"_T(\d{2}[A-Z]{3})_")


def tile_of(scene_name: str) -> str:
    m = TILE_RE.search(scene_name)
    return m.group(1) if m else scene_name


def load_mask(scene_dir, firms: pd.DataFrame, buffer_px: int, day_window: int,
              label_mode: str = "firms", nbr_threshold: float = -0.05, near_px: int = 150):
    """Fire mask for a scene.

    firms:   a square of +-buffer_px around every FIRMS hotspot (weak, blocky labels; FIRMS
             pixels are 375 m and only mark where the satellite saw heat, not the whole scar)
    refined: firms squares PLUS pixels with NBR < nbr_threshold within near_px (10 m px;
             150 = 1.5 km) of a hotspot - FIRMS says where, the SWIR/NIR burn index says how far
    """
    day = datetime.strptime((scene_dir / "date.txt").read_text().strip(), "%Y-%m-%d").date()
    near = firms[
        pd.to_datetime(firms["acq_date"]).dt.date.between(day - timedelta(days=day_window),
                                                           day + timedelta(days=day_window))
    ]
    lons, lats = near["longitude"].to_numpy(), near["latitude"].to_numpy()
    with rasterio.open(scene_dir / "B02.tif") as src:
        mask = hotspot_mask(src.shape, src.transform, lons, lats, buffer_px, crs=src.crs)
        nodata = src.read(1) == 0
        transform, crs = src.transform, src.crs
    if label_mode == "refined" and len(near):
        with rasterio.open(scene_dir / "B08.tif") as s8, rasterio.open(scene_dir / "B12.tif") as s12:
            index = nbr(s8.read(1), s12.read(1))
        close = hotspot_mask(mask.shape, transform, lons, lats, near_px, crs=crs).astype(bool)
        mask = (mask.astype(bool) | ((index < nbr_threshold) & close)).astype(np.uint8)
    mask[nodata] = 0  # no fire labels outside the satellite swath (nodata)
    return mask, len(near)


def scene_date(scene_dir):
    return datetime.strptime((scene_dir / "date.txt").read_text().strip(), "%Y-%m-%d").date()


def auto_fire_start(firms: pd.DataFrame, min_hotspots: int = 30):
    """First day with at least min_hotspots FIRMS detections (start of the big fires)."""
    counts = firms.groupby("acq_date").size()
    days = sorted(counts[counts >= min_hotspots].index)
    return datetime.strptime(days[0], "%Y-%m-%d").date() if days else None


def empty_mask(scene_dir) -> np.ndarray:
    with rasterio.open(scene_dir / "B02.tif") as src:
        return np.zeros(src.shape, dtype=np.uint8)


def load_mask_dnbr(post_dir, pre_dir, firms: pd.DataFrame, fire_start, near_px: int = 300,
                   threshold: float = 0.27, day_window: int = 2):
    """Burn-scar mask from the differenced NBR of a pre-fire and a post-fire scene.

    dNBR = NBR(pre) - NBR(post); > 0.27 is the usual USGS "moderate burn severity" cut.
    The mask is kept only within near_px (10 m px; 300 = 3 km) of a FIRMS hotspot detected
    between fire_start and the post scene, which removes seasonal / cloud / shadow changes.
    The label uses the PRE image too, but the model only ever sees the post image, so
    learning it is a real task (recognise a burn scar without knowing the "before"), and the
    single-image NBR baseline is a fair opponent. Returns None if the grids differ.
    """
    post_date = scene_date(post_dir)
    hot = firms[pd.to_datetime(firms["acq_date"]).dt.date.between(
        fire_start, post_date + timedelta(days=day_window))]
    with rasterio.open(post_dir / "B02.tif") as src:
        shape, transform, crs = src.shape, src.transform, src.crs
    def read(d, band):
        with rasterio.open(d / f"{band}.tif") as s:
            return s.read(1)
    pre8, pre12, post8, post12 = (read(pre_dir, "B08"), read(pre_dir, "B12"),
                                  read(post_dir, "B08"), read(post_dir, "B12"))
    if pre8.shape != shape:
        return None
    dnbr = nbr(pre8, pre12) - nbr(post8, post12)
    close = hotspot_mask(shape, transform, hot["longitude"].to_numpy(), hot["latitude"].to_numpy(),
                         near_px, crs=crs).astype(bool)
    mask = (dnbr > threshold) & (pre8 > 0) & (post8 > 0) & close
    return mask.astype(np.uint8), len(hot)


def load_image(scene_dir) -> np.ndarray:
    arrays = []
    for band in BANDS:
        with rasterio.open(scene_dir / f"{band}.tif") as src:
            arrays.append(src.read(1))
    return np.stack(arrays)  # uint16 digital numbers; scaled per patch to save memory


def patch_fire_grid(mask: np.ndarray, size: int) -> np.ndarray:
    """(rows, cols) bool grid: does each size x size patch contain fire?"""
    nr, nc = mask.shape[0] // size, mask.shape[1] // size
    m = mask[:nr * size, :nc * size].reshape(nr, size, nc, size)
    return m.any(axis=(1, 3))


def assign_blocks(blocks: dict, seed: int = 0, train: float = 0.70, val: float = 0.15) -> dict:
    """blocks: {key: has_fire}. Deal fire and no-fire blocks separately into splits."""
    rng = np.random.default_rng(seed)
    out = {}
    for has_fire in (True, False):
        keys = sorted(k for k, v in blocks.items() if v == has_fire)
        rng.shuffle(keys)
        n = len(keys)
        n_val, n_train = round(n * val), round(n * train)
        if has_fire and n >= 3:  # every split must see some fire
            n_val = max(n_val, 1)
            n_train = min(n_train, n - n_val - 1)
        for i, k in enumerate(keys):
            out[k] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return out


def assign_tiles(tile_fire: dict) -> dict:
    """tile_fire: {tile: number of fire patches}. Biggest fire -> train, 2nd -> val, 3rd -> test."""
    order = sorted(tile_fire, key=lambda t: (-tile_fire[t], t))
    out = {t: "train" for t in order}
    if len(order) >= 3:
        out[order[1]], out[order[2]] = "val", "test"
    return out


def on_split_boundary(ri: int, ci: int, tile: str, bmap: dict, block: int) -> bool:
    """True if a val/test patch touches (side or corner) a block of a different split."""
    br, bc = ri // block, ci // block
    own = bmap[(tile, br, bc)]
    if own == "train":
        return False
    dr = [-1] * (ri % block == 0) + [1] * (ri % block == block - 1)
    dc = [-1] * (ci % block == 0) + [1] * (ci % block == block - 1)
    neighbours = [(a, 0) for a in dr] + [(0, b) for b in dc] + [(a, b) for a in dr for b in dc]
    return any(bmap.get((tile, br + a, bc + b), own) != own for a, b in neighbours)


def iter_patches(image, size):
    """Yield (row_idx, col_idx, image_patch); skips nodata-heavy tiles."""
    _, h, w = image.shape
    for ri in range(h // size):
        for ci in range(w // size):
            img = image[:, ri * size:(ri + 1) * size, ci * size:(ci + 1) * size]
            if (img[0] == 0).mean() > 0.5:  # outside the satellite swath
                continue
            yield ri, ci, img.astype(np.float32) / 10000.0  # L2A reflectance scale


DNBR_CTX = {}  # scene_dir -> (kind, pre_dir, fire_start)


def prepare_dnbr_scenes(scenes, args):
    """Pair every post-fire scene with the latest pre-fire scene of the same tile.

    Pre-fire scenes stay in the dataset as all-zero negatives. Post-fire scenes of tiles
    without a pre-fire scene are skipped (download one with sentinel.py --date <before fire>).
    """
    kept = []
    by_region = {}
    for r, d, f in scenes:
        by_region.setdefault(r, []).append((d, f))
    for region, items in by_region.items():
        firms = items[0][1]
        fire_start = args.fire_start or auto_fire_start(firms)
        if fire_start is None:
            print(f"{region}: no fire start found in FIRMS data")
            continue
        print(f"{region}: fire start {fire_start}")
        pre = {}
        for d, _ in items:
            if scene_date(d) < fire_start:
                t = tile_of(d.name)
                if t not in pre or scene_date(d) > scene_date(pre[t]):
                    pre[t] = d
        for d, f in items:
            t = tile_of(d.name)
            if scene_date(d) < fire_start:
                DNBR_CTX[d] = ("pre", None, fire_start)
            elif t in pre:
                DNBR_CTX[d] = ("post", pre[t], fire_start)
            else:
                print(f"  skip {d.name}: no pre-fire scene for tile {t}")
                continue
            kept.append((region, d, f))
    return kept


def scene_dnbr_mask(region, scene_dir, firms, args):
    kind, pre_dir, fire_start = DNBR_CTX[scene_dir]
    if kind == "pre":
        return empty_mask(scene_dir), 0
    out = load_mask_dnbr(scene_dir, pre_dir, firms, fire_start, args.near_px_dnbr,
                         args.dnbr_threshold, args.day_window)
    if out is None:
        print(f"  {scene_dir.name}: grid differs from pre-fire scene {pre_dir.name}, mask left empty")
        return empty_mask(scene_dir), 0
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", choices=REGIONS, help="use only this region, split by spatial blocks")
    p.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    p.add_argument("--split-mode", choices=["auto", "tile", "block"], default="auto",
                   help="auto = tile if the region has 3+ tiles, else block")
    p.add_argument("--block-patches", type=int, default=8, help="block side, in patches")
    p.add_argument("--buffer-px", type=int, default=25)
    p.add_argument("--label-mode", choices=["firms", "refined", "dnbr"], default="dnbr",
                   help="dnbr = burn scar from pre/post-fire dNBR near hotspots (recommended); "
                        "firms = hotspot squares only; refined = squares + NBR scar near hotspots")
    p.add_argument("--fire-start", type=lambda x: datetime.strptime(x, "%Y-%m-%d").date(),
                   help="dnbr: first day of the fires (default: first day with 30+ hotspots)")
    p.add_argument("--dnbr-threshold", type=float, default=0.27)
    p.add_argument("--near-px-dnbr", type=int, default=300,
                   help="dnbr: max distance (10 m px) from a hotspot for a burned pixel")
    p.add_argument("--nbr-threshold", type=float, default=-0.05)
    p.add_argument("--near-px", type=int, default=150, help="refined labels: max distance to a hotspot")
    p.add_argument("--day-window", type=int, default=2)
    p.add_argument("--neg-ratio", type=float, default=3.0,
                   help="keep this many fire-free patches per fire patch in train (0 = keep all)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    regions = [args.region] if args.region else list(REGIONS)
    scenes = []  # (region, scene_dir, firms)
    for region in regions:
        region_dir = RAW_DIR / region
        if not (region_dir / "firms.csv").exists():
            continue
        firms = pd.read_csv(region_dir / "firms.csv")
        scenes += [(region, d, firms) for d in sorted(region_dir.iterdir()) if d.is_dir()]

    if args.label_mode == "dnbr":
        scenes = prepare_dnbr_scenes(scenes, args)

    # pass 1 (cheap): which blocks of which tile ever contain fire?
    masks, blocks, tile_fire = {}, {}, {}
    for region, scene_dir, firms in scenes:
        if args.label_mode == "dnbr":
            mask, n_hot = scene_dnbr_mask(region, scene_dir, firms, args)
        else:
            mask, n_hot = load_mask(scene_dir, firms, args.buffer_px, args.day_window,
                                    args.label_mode, args.nbr_threshold, args.near_px)
        masks[scene_dir] = mask
        print(f"{scene_dir.name}: {n_hot} hotspots in date window, {int(mask.sum())} fire pixels")
        grid = patch_fire_grid(mask, args.patch_size)
        tile = tile_of(scene_dir.name)
        tile_fire[tile] = tile_fire.get(tile, 0) + int(grid.sum())
        for ri in range(grid.shape[0]):
            for ci in range(grid.shape[1]):
                key = (tile, ri // args.block_patches, ci // args.block_patches)
                blocks[key] = blocks.get(key, False) or bool(grid[ri, ci])
    mode = args.split_mode
    if mode == "auto":
        mode = "tile" if len(tile_fire) >= 3 else "block"
    bmap, tmap = {}, {}
    if args.region and mode == "tile":
        tmap = assign_tiles(tile_fire)
        for t in sorted(tmap, key=lambda t: tmap[t]):
            print(f"tile {t}: {tile_fire[t]} fire patches (summed over dates) -> {tmap[t]}")
    elif args.region:
        bmap = assign_blocks(blocks, args.seed)
        print(f"{len(blocks)} blocks, {sum(blocks.values())} with fire")

    # pass 2: cut and save patches
    stats = {s: [0, 0] for s in ("train", "val", "test")}  # [fire patches, empty patches]
    for region, scene_dir, _ in scenes:
        image, mask, tile, n = load_image(scene_dir), masks[scene_dir], tile_of(scene_dir.name), 0
        for ri, ci, img_p in iter_patches(image, args.patch_size):
            if args.region and tmap:
                split = tmap[tile]
            elif args.region:
                if on_split_boundary(ri, ci, tile, bmap, args.block_patches):
                    continue
                split = bmap[(tile, ri // args.block_patches, ci // args.block_patches)]
            else:
                split = REGIONS[region]["split"]
            mask_p = mask[ri * args.patch_size:(ri + 1) * args.patch_size,
                          ci * args.patch_size:(ci + 1) * args.patch_size]
            out_dir = PROCESSED_DIR / split
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / f"{region}_{scene_dir.name}_{ri}_{ci}.npz",
                                image=img_p, mask=mask_p)
            stats[split][0 if mask_p.any() else 1] += 1
            n += 1
        print(f"  {scene_dir.name}: wrote {n} patches")

    # thin out fire-free train patches to neg_ratio x fire patches
    if args.neg_ratio > 0 and stats["train"][0] > 0:
        empties = [f for f in sorted((PROCESSED_DIR / "train").glob("*.npz"))
                   if not np.load(f)["mask"].any()]
        keep = int(args.neg_ratio * stats["train"][0])
        for f in rng.permutation(empties)[keep:]:
            f.unlink()
            stats["train"][1] -= 1

    print("\nsplit   fire_patches  empty_patches")
    for s, (fire, empty) in stats.items():
        print(f"{s:6}  {fire:12}  {empty:13}")
    for s in ("train", "val", "test"):
        if stats[s][0] == 0:
            print(f"WARNING: no fire patches in {s} - download more FIRMS days / scenes.")


if __name__ == "__main__":
    main()
