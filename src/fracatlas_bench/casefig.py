"""Example test images for the paper: released ConvNeXt-Tiny (ONNX) scores, occlusion maps and reference boxes.

Cases are chosen by a fixed rule on the test split, not by eye:
  * the two fractured images with the highest score (correct, confident),
  * the two fractured images with the lowest score (missed fractures),
  * the non-fractured image with the highest score (false alarm),
  * the fractured image that the app refers to a clinician with the score closest to 0.5.
The occlusion map is model-agnostic (works on the ONNX file): a grey patch slides over the image and the map shows
how much the fracture logit drops when each region is hidden. The logit is used rather than the probability because
near 0 or 1 the probability barely moves, so a probability map of a confident case would be mostly noise.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

RED, BLUE, YELLOW, GREEN = "#C8102E", "#1F4E9C", "#E3A800", "#5FA65A"


def open_gray(path):
    """Grayscale image; a few FracAtlas JPEGs end a few bytes early and are decoded as far as the data goes, exactly
    as in training (fracatlas_bench.train)."""
    from PIL import Image, ImageFile
    try:
        return Image.open(path).convert("L")
    except OSError as err:
        if "truncated" not in str(err):
            raise
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            return Image.open(path).convert("L")
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = False


def letterbox(gray: np.ndarray, size: int) -> tuple:
    """Fit a grey image into size x size with zero padding (as the release preprocessing). Returns canvas, scale, offset."""
    from PIL import Image

    h, w = gray.shape
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = Image.fromarray(gray).resize((nw, nh), Image.BILINEAR)
    canvas = np.zeros((size, size), np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = np.asarray(img)
    return canvas, s, (ox, oy)


def normalise(canvas: np.ndarray, mean: List[float], std: List[float]) -> np.ndarray:
    g = canvas.astype(np.float32) / 255
    return np.stack([(g - m) / sd for m, sd in zip(mean, std)])[None].astype(np.float32)


def yolo_boxes(label_file: Path, w: int, h: int, scale: float, offset: tuple) -> List[tuple]:
    """YOLO boxes (class cx cy bw bh, normalised to the original image) mapped to the letterboxed canvas (x0, y0, x1, y1)."""
    if not label_file.exists():
        return []
    out = []
    for line in label_file.read_text().split("\n"):
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x0, y0 = (cx - bw / 2) * w * scale + offset[0], (cy - bh / 2) * h * scale + offset[1]
        out.append((x0, y0, x0 + bw * w * scale, y0 + bh * h * scale))
    return out


def occlusion_map(x: np.ndarray, prob: Callable[[np.ndarray], np.ndarray], patch: int, stride: int,
                  batch: int = 16) -> np.ndarray:
    """Drop in fracture probability when a patch x patch square is set to 0 (the normalised mean grey)."""
    size = x.shape[-1]
    base = float(prob(x)[0])
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    heat, count = np.zeros((size, size)), np.zeros((size, size))
    coords = [(i, j) for i in starts for j in starts]
    for k in range(0, len(coords), batch):
        chunk = coords[k:k + batch]
        xb = np.repeat(x, len(chunk), 0)
        for n, (i, j) in enumerate(chunk):
            xb[n, :, i:i + patch, j:j + patch] = 0
        drops = base - prob(xb)
        for (i, j), d in zip(chunk, drops):
            heat[i:i + patch, j:j + patch] += d
            count[i:i + patch, j:j + patch] += 1
    return heat / np.maximum(count, 1)


def choose_cases(scores: pd.DataFrame, refer_below: float) -> pd.DataFrame:
    """scores: image_id, fractured, p. Returns the six cases with a 'kind' column, in figure order."""
    frac, normal = scores[scores.fractured == 1], scores[scores.fractured == 0]
    conf = np.maximum(scores.p, 1 - scores.p)
    referred = scores[(scores.fractured == 1) & (conf < refer_below)]
    picks = [frac.nlargest(2, "p").assign(kind="fracture found"),
             frac.nsmallest(2, "p").assign(kind="fracture missed"),
             normal.nlargest(1, "p").assign(kind="false alarm")]
    if len(referred):
        r = referred.assign(gap=(referred.p - 0.5).abs()).nsmallest(1, "gap").drop(columns="gap")
        picks.append(r.assign(kind="referred to clinician"))
    out = pd.concat(picks)
    return out[~out.image_id.duplicated()].reset_index(drop=True)


def draw(cases: List[Dict], out: Path, threshold: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    reds = LinearSegmentedColormap.from_list("reds_alpha", [(0.78, 0.06, 0.18, 0.0), (0.78, 0.06, 0.18, 0.75)])
    n = len(cases)
    cols = 3 if n > 3 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.0, 3.0 * rows), layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, c in zip(axes, cases):
        size = c["canvas"].shape[0]
        ys, xs = np.nonzero(c["canvas"] > 0)
        crop = (max(xs.min() - 4, 0), min(xs.max() + 4, size), max(ys.min() - 4, 0), min(ys.max() + 4, size)) \
            if len(xs) else (0, size, 0, size)
        ax.imshow(c["canvas"], cmap="gray", vmin=0, vmax=255)
        pos = np.clip(c["heat"], 0, None)
        if pos.max() > 0:
            ax.imshow(pos / pos.max(), cmap=reds, vmin=0, vmax=1)
        for (x0, y0, x1, y1) in c["boxes"]:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=GREEN, lw=1.6))
        ax.set_xlim(crop[0], crop[1]); ax.set_ylim(crop[3], crop[2]); ax.axis("off")
        colour = {"fracture found": BLUE, "fracture missed": RED, "false alarm": RED,
                  "referred to clinician": YELLOW}[c["kind"]]
        ax.set_title(f"{c['kind']}\n{c['region']}, p = {c['p']:.3f}", fontsize=8.5, color=colour)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fracatlas_cases.pdf"); fig.savefig(out / "fracatlas_cases.png", dpi=200)
    np.savez_compressed(out / "cases.npz", **{f"{k}_{i}": np.asarray(c[k], dtype=object if k in ("kind", "region") else None)
                                             for i, c in enumerate(cases) for k in ("canvas", "heat", "boxes", "p", "kind", "region")})
    plt.close(fig)


def run(root: str, df: pd.DataFrame, onnx_file: str, cfg: dict, out_dir: str, patch: int = 48, stride: int = 16) -> dict:
    """df: metadata with split column (fracatlas_bench.data). Scores every test image, then draws the six cases."""
    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(onnx_file)
    inp = sess.get_inputs()[0].name
    batched = not isinstance(sess.get_inputs()[0].shape[0], int)

    def logit(x: np.ndarray) -> np.ndarray:
        if batched:
            z = sess.run(None, {inp: x})[0][:, 0]
        else:
            z = np.array([sess.run(None, {inp: x[i:i + 1]})[0][0, 0] for i in range(len(x))])
        return z / cfg["temperature"]

    def prob(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-logit(x)))

    test = df[df.split == "test"].reset_index(drop=True)
    rows, prepared = [], {}
    for r in test.itertuples():
        gray = np.asarray(open_gray(r.path))
        canvas, s, off = letterbox(gray, cfg["size"])
        x = normalise(canvas, cfg["mean"], cfg["std"])
        rows.append({"image_id": r.image_id, "fractured": int(r.fractured), "region": r.region, "p": float(prob(x)[0])})
        prepared[r.image_id] = (gray.shape, canvas, s, off, x, r.path)
    scores = pd.DataFrame(rows)
    chosen = choose_cases(scores, cfg["refer_below_confidence"])
    cases = []
    for c in chosen.itertuples():
        (h, w), canvas, s, off, x, path = prepared[c.image_id]
        label = Path(root) / "Annotations" / "YOLO" / (Path(path).stem + ".txt")
        cases.append({"image_id": c.image_id, "kind": c.kind, "region": c.region, "p": c.p, "fractured": c.fractured,
                      "canvas": canvas, "boxes": yolo_boxes(label, w, h, s, off) if c.fractured else [],
                      "heat": occlusion_map(x, logit, patch, stride)})
    out = Path(out_dir)
    draw(cases, out, cfg["threshold"])
    for c in cases:
        m = np.zeros(c["heat"].shape, bool)
        for (x0, y0, x1, y1) in c["boxes"]:
            m[int(max(y0 - 16, 0)):int(y1 + 16), int(max(x0 - 16, 0)):int(x1 + 16)] = True
        pos = np.clip(c["heat"], 0, None)
        c["max_logit_drop"] = round(float(c["heat"].max()), 3)
        c["share_of_drop_near_boxes"] = round(float(pos[m].sum() / pos.sum()), 3) if pos.sum() > 0 and m.any() else None
        c["box_area_share"] = round(float(m.mean()), 3) if m.any() else None
    summary = {"rule": __doc__.split("\n\n")[1].strip(), "threshold": cfg["threshold"],
               "refer_below_confidence": cfg["refer_below_confidence"], "patch": patch, "stride": stride,
               "test_images": len(scores),
               "cases": [{k: c[k] for k in ("image_id", "kind", "region", "fractured")} | {"p": round(c["p"], 4),
                         "boxes": len(c["boxes"]), "max_logit_drop": c["max_logit_drop"],
                         "share_of_drop_near_boxes": c["share_of_drop_near_boxes"],
                         "box_area_share": c["box_area_share"]} for c in cases]}
    scores.to_csv(out / "test_scores_released_model.csv", index=False)
    (out / "case_figure.json").write_text(json.dumps(summary, indent=1))
    return summary


def redraw(npz_file: str, out_dir: str) -> None:
    """Draw the figure again from the saved arrays (no model or data needed)."""
    z = np.load(npz_file, allow_pickle=True)
    n = len([k for k in z.files if k.startswith("canvas_")])
    cases = [{"canvas": z[f"canvas_{i}"], "heat": z[f"heat_{i}"], "boxes": [tuple(b) for b in z[f"boxes_{i}"]],
              "p": float(z[f"p_{i}"]), "kind": str(z[f"kind_{i}"]), "region": str(z[f"region_{i}"])} for i in range(n)]
    draw(cases, Path(out_dir), 0.0)
