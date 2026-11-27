"""External for the comparative mri experiment."""

from pathlib import Path

import pandas as pd

from .config import OUT_DIR, TEST_DIR
from .data import Volumes, load_nii, resize
from .metrics import centroid_dist, dice, dice_labels


def evaluate_external(pred_dir, label):
    """В pred_dir для каждой пары из eval_pairs.csv: <moving>__<fixed>_mask.nii.gz — эталонная (gold) маска
    moving, перенесённая полем внешнего метода (nearest); опционально ..._labels.nii.gz."""
    print(f"[ЭТАП] Оценка внешнего метода '{label}' на независимом test", flush=True)
    test_v = Volumes(TEST_DIR)
    by_name = {v["name"]: v for v in test_v.items}
    rows = []
    for _, r in pd.read_csv(OUT_DIR / "eval_pairs.csv").iterrows():
        pm = Path(pred_dir) / f"{r.moving}__{r.fixed}_mask.nii.gz"
        if not pm.exists():
            print(f"[WARN] нет {pm}")
            continue
        fx = by_name[r.fixed]
        kind, tgt = ("gold", fx["gold"]) if fx["gold"] is not None else ("otsu", fx["otsu"])
        pred = (resize(load_nii(pm), "nearest") > 0.5).float()[None]
        tgt = tgt[None].float()
        row = {"name": f"{r.moving}__{r.fixed}", "scene": r.moving,
               f"dice_{kind}_full": dice(pred, tgt), "centroid_dist_full": centroid_dist(pred, tgt)}
        pl = Path(pred_dir) / f"{r.moving}__{r.fixed}_labels.nii.gz"
        if pl.exists() and fx["labels"] is not None:
            row["dice_lab_full"] = dice_labels(resize(load_nii(pl), "nearest")[None], fx["labels"][None].float())
        rows.append(row)
    out = OUT_DIR / label / "seed0"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "test_pairs.csv", index=False)
    print(f"сохранено {out / 'test_pairs.csv'}; затем: --aggregate")


# ==========================================
# Агрегация и статистика (идентична reg_experiments.py)
# ==========================================
