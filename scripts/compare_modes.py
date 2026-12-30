"""Compare background removal modes side by side on a folder of images.

Runs every image through the current pipeline and the optional switches
(pad, foreground refinement, mask filter/precision), using the same functions
and pinned BiRefNet revision as the service, and writes:

  sheet_<image>.jpg   original + each mode composited on grey, white, magenta
  zoom_<image>.png    the same, cropped to the busiest edge region, enlarged
  timings.json        per image and mode: inference, post-processing, total

Usage (from the repo root, with the package installed in a venv):

  python scripts/compare_modes.py IMAGES_DIR OUT_DIR [--device mps|cpu|cuda]

Images are loaded the way the service loads a URL: Image.open(...).convert("RGB"),
with no EXIF rotation. The model runs FP32 off CUDA; production runs it under
CUDA autocast (FP16), so masks can differ slightly from production.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from remote_inference import background_removal as br  # noqa: E402

# name -> (resize_mode, mask_resample, mask_precision, refine_foreground)
VARIANTS = {
    "current": ("squash", "default", "truncate8", False),
    "refine": ("squash", "default", "truncate8", True),
    "pad": ("pad", "default", "truncate8", False),
    "pad+refine": ("pad", "default", "truncate8", True),
    # Today's default filter is already bicubic, so the alternative is lanczos.
    "lanczos": ("squash", "lanczos", "truncate8", False),
    "refine+lanczos": ("squash", "lanczos", "truncate8", True),
    "pad+lanczos": ("pad", "lanczos", "truncate8", False),
    "pad+refine+lanczos": ("pad", "lanczos", "truncate8", True),
    "float-mask": ("squash", "default", "float", False),
    "refine+float-mask": ("squash", "default", "float", True),
}
BACKGROUNDS = {"grey": (128, 128, 128), "white": (255, 255, 255), "magenta": (255, 0, 200)}
TILE_HEIGHT = 300
ZOOM_TILE = 240
LABEL_HEIGHT = 22
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def pick_device(requested):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def composite(rgba, color):
    background = Image.new("RGB", rgba.size, color)
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def busiest_edge_box(mask):
    """Square box around the region with the most semi-transparent pixels."""
    alpha = np.asarray(mask).astype(np.float32)
    soft = ((alpha > 8) & (alpha < 247)).astype(np.float32)
    width, height = mask.size
    side = max(48, min(width, height) // 12)
    step = max(1, side // 4)
    integral = np.pad(soft.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, best_box = -1.0, (0, 0, side, side)
    for top in range(0, max(1, height - side + 1), step):
        for left in range(0, max(1, width - side + 1), step):
            total = (integral[top + side, left + side] - integral[top, left + side]
                     - integral[top + side, left] + integral[top, left])
            if total > best:
                best, best_box = total, (left, top, left + side, top + side)
    return best_box


def label(tile, text):
    canvas = Image.new("RGB", (tile.width, tile.height + LABEL_HEIGHT), (24, 24, 24))
    canvas.paste(tile, (0, LABEL_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((4, 3), text, fill=(240, 240, 240), font=font)
    return canvas


def grid(rows):
    width = sum(tile.width for tile in rows[0])
    height = sum(row[0].height for row in rows)
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    y = 0
    for row in rows:
        x = 0
        for tile in row:
            sheet.paste(tile, (x, y))
            x += tile.width
        y += row[0].height
    return sheet


def run_model(remover, image, resize_mode, device):
    tensor, box = br.preprocess(image, resize_mode, remover.image_size)
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        pred = remover.model(tensor.unsqueeze(0).to(device))[-1].sigmoid()[0].squeeze()
    pred = pred.float().cpu()
    sync(device)
    return pred, box, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--variants", help="comma-separated subset of: " + ",".join(VARIANTS))
    args = parser.parse_args()
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    remover = br.BackgroundRemover()
    remover.device = device
    remover.load_model()  # BIREFNET_MODEL_ID at BIREFNET_REVISION

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    # Warm up so the first image's timing is not mostly graph/kernel set-up.
    run_model(remover, Image.new("RGB", (640, 480)), "squash", device)

    timings = {}
    for path in paths:
        image = Image.open(path).convert("RGB")
        print(f"{path.name} {image.size}", flush=True)
        preds = {}
        for mode in sorted({VARIANTS[name][0] for name in variants}):
            preds[mode] = run_model(remover, image, mode, device)
        results, timings[path.name] = {}, {"size": image.size}
        for name in variants:
            resize_mode, resample, precision, refine = VARIANTS[name]
            pred, box, inference_time = preds[resize_mode]
            start = time.perf_counter()
            mask = br.postprocess_mask(
                pred, image.size, box, br.MASK_RESAMPLE_FILTERS[resample], precision
            )
            rgb = br.refine_foreground(image, mask, device) if refine else image.copy()
            sync(device)
            rgba = rgb.copy()
            rgba.putalpha(mask)
            post_time = time.perf_counter() - start
            results[name] = rgba
            timings[path.name][name] = {
                "inference_s": round(inference_time, 3),
                "postprocess_s": round(post_time, 3),
                "total_s": round(inference_time + post_time, 3),
            }
        reference = np.asarray(results["current"].getchannel("A")).astype(np.float32) \
            if "current" in results else None
        for name, rgba in results.items():
            if reference is not None:
                alpha = np.asarray(rgba.getchannel("A")).astype(np.float32)
                timings[path.name][name]["mean_abs_alpha_diff_vs_current"] = round(
                    float(np.abs(alpha - reference).mean()), 3)

        scale = TILE_HEIGHT / image.height
        tile_size = (max(1, round(image.width * scale)), TILE_HEIGHT)
        zoom_box = busiest_edge_box(results[variants[0]].getchannel("A"))
        sheet_rows, zoom_rows = [], []
        for bg_name, color in BACKGROUNDS.items():
            row = [label(image.resize(tile_size, Image.Resampling.LANCZOS), f"original / {bg_name}")]
            zoom_row = [label(image.crop(zoom_box).resize((ZOOM_TILE, ZOOM_TILE),
                                                          Image.Resampling.NEAREST), "original")]
            for name, rgba in results.items():
                flat = composite(rgba, color)
                row.append(label(flat.resize(tile_size, Image.Resampling.LANCZOS), name))
                zoom_row.append(label(flat.crop(zoom_box).resize((ZOOM_TILE, ZOOM_TILE),
                                                                 Image.Resampling.NEAREST), name))
            sheet_rows.append(row)
            zoom_rows.append(zoom_row)
        grid(sheet_rows).save(args.out / f"sheet_{path.stem}.jpg", quality=90)
        grid(zoom_rows).save(args.out / f"zoom_{path.stem}.png")

    summary = {}
    for name in variants:
        totals = [timings[p][name]["total_s"] for p in timings]
        posts = [timings[p][name]["postprocess_s"] for p in timings]
        summary[name] = {
            "median_total_s": round(statistics.median(totals), 3),
            "median_postprocess_s": round(statistics.median(posts), 3),
            "max_postprocess_s": round(max(posts), 3),
        }
    report = {"device": device, "torch": torch.__version__,
              "revision": br.BIREFNET_REVISION, "summary": summary, "images": timings}
    (args.out / "timings.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"device": device, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
