"""Cli for the comparative aerial experiment."""

import argparse
import json
from pathlib import Path

import torch

from .config import CONFIGS, GT_CSV, OUT_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR
from .data import PairDataset, check_scene_overlap, load_gt
from .external import evaluate_external
from .statistics import aggregate
from .train import run_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--figs", type=int, default=6, help="сколько validation-пар сохранить как рисунки (1-й сид)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--ref", default="kan3_sep", help="опорный конфиг для парных тестов")
    ap.add_argument("--eval_external", default=None)
    ap.add_argument("--label", default="external")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    if args.eval_external:
        evaluate_external(args.eval_external, args.label)
    elif args.aggregate:
        aggregate(args.ref)
    else:
        print("[ЭТАП 1/5] Определение устройства и подготовка окружения", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
        print(f"Устройство: {device_name}; PyTorch: {torch.__version__}", flush=True)
        (OUT_DIR / "env.json").write_text(json.dumps(
            {"torch": torch.__version__, "device": device_name}, ensure_ascii=False))

        print("[ЭТАП 2/5] Загрузка train и validation", flush=True)
        train_ds, val_ds = PairDataset(TRAIN_DIR, augment=True), PairDataset(VAL_DIR)
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise RuntimeError("Train и validation должны содержать хотя бы одну корректную пару *_R/*_T")

        test_ds = None
        if Path(TEST_DIR).exists():
            candidate_test_ds = PairDataset(TEST_DIR)
            if len(candidate_test_ds) > 0:
                test_ds = candidate_test_ds
            else:
                print("[WARN] Папка test существует, но корректных пар в ней нет; независимый test пропущен", flush=True)
        else:
            print("[INFO] Папка test не найдена. Основной test_pairs.csv будет рассчитан по ВСЕМ парам validation.", flush=True)

        split_sets = {"train": train_ds, "val": val_ds}
        if test_ds is not None:
            split_sets["test"] = test_ds
        check_scene_overlap(split_sets)
        gt = load_gt(GT_CSV)

        total_runs = len(args.configs) * len(args.seeds)
        run_number = 0
        print(f"[ЭТАП 3/5] Обучение и оценка: {total_runs} запуск(ов)", flush=True)
        for name in args.configs:
            if name not in CONFIGS:
                raise KeyError(f"Неизвестная конфигурация '{name}'. Доступны: {list(CONFIGS)}")
            for seed in args.seeds:
                run_number += 1
                print(f"\n========== Запуск {run_number}/{total_runs}: {name}, seed={seed} ==========", flush=True)
                n_figs = args.figs if seed == min(args.seeds) else 0
                run_one(name, CONFIGS[name], seed, (train_ds, val_ds, test_ds), device, gt, n_figs)

        print("[ЭТАП 4/5] Все запуски завершены; test_pairs.csv содержит validation", flush=True)
        print("[ЭТАП 5/5] Готово. Для сводных таблиц выполните запуск с --aggregate.", flush=True)
