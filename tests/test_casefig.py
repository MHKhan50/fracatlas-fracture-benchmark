import numpy as np
import pandas as pd

from fracatlas_bench.casefig import choose_cases, draw, letterbox, occlusion_map, redraw, yolo_boxes


def test_letterbox_and_boxes(tmp_path):
    gray = np.full((200, 100), 128, np.uint8)
    canvas, s, off = letterbox(gray, 64)
    assert canvas.shape == (64, 64) and off == (16, 0) and abs(s - 0.32) < 1e-9
    lab = tmp_path / "a.txt"
    lab.write_text("0 0.5 0.5 0.2 0.1\n")
    (x0, y0, x1, y1), = yolo_boxes(lab, 100, 200, s, off)
    assert abs((x0 + x1) / 2 - 32) < 1e-6 and abs((y0 + y1) / 2 - 32) < 1e-6
    assert yolo_boxes(tmp_path / "missing.txt", 100, 200, s, off) == []


def test_occlusion_finds_the_region_the_model_uses():
    x = np.zeros((1, 3, 32, 32), np.float32)
    x[:, :, 4:8, 20:24] = 1.0

    def prob(b):
        return b[:, 0, 4:8, 20:24].mean(axis=(1, 2)) * 0.9

    heat = occlusion_map(x, prob, patch=8, stride=4)
    i, j = np.unravel_index(heat.argmax(), heat.shape)
    assert 0 <= i < 12 and 16 <= j < 28 and heat[24:, :8].max() == 0


def test_choose_cases_rule():
    s = pd.DataFrame({"image_id": list("abcdefgh"), "fractured": [1, 1, 1, 1, 1, 0, 0, 0],
                      "p": [0.99, 0.95, 0.05, 0.10, 0.52, 0.90, 0.10, 0.20]})
    c = choose_cases(s, 0.8)
    assert list(c.image_id) == ["a", "b", "c", "d", "f", "e"]
    assert list(c.kind) == ["fracture found"] * 2 + ["fracture missed"] * 2 + ["false alarm", "referred to clinician"]


def test_draw_writes_files(tmp_path):
    canvas = np.zeros((32, 32), np.uint8); canvas[4:28, 8:24] = 120
    cases = [{"kind": k, "region": "hand", "p": 0.5, "canvas": canvas, "boxes": [(10, 10, 20, 20)],
              "heat": np.random.default_rng(0).normal(size=(32, 32))}
             for k in ("fracture found", "fracture missed", "false alarm", "referred to clinician")]
    draw(cases, tmp_path, 0.5)
    assert (tmp_path / "fracatlas_cases.pdf").exists() and (tmp_path / "fracatlas_cases.png").exists()


def test_redraw_from_saved_arrays(tmp_path):
    canvas = np.zeros((32, 32), np.uint8); canvas[4:28, 8:24] = 120
    cases = [{"kind": "fracture found", "region": "hand", "p": 0.9, "canvas": canvas, "boxes": [(10, 10, 20, 20)],
              "heat": np.ones((32, 32))}, {"kind": "false alarm", "region": "leg", "p": 0.8, "canvas": canvas,
              "boxes": [], "heat": np.zeros((32, 32))}]
    draw(cases, tmp_path / "a", 0.5)
    redraw(str(tmp_path / "a" / "cases.npz"), str(tmp_path / "b"))
    assert (tmp_path / "b" / "fracatlas_cases.png").exists()
