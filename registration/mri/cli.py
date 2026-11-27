"""Cli for the comparative mri experiment."""

import argparse
import json

import pandas as pd
import torch

from .config import CONFIGS, OUT_DIR, PAIRS_PER_VOLUME, TEST_DIR, TRAIN_DIR, VAL_DIR
from .data import Volumes, make_pairs
from .external import evaluate_external
from .statistics import aggregate
from .train import run_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--figs", type=int, default=6, help="сколько validation-пар сохранить как рисунки (1-й сид)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--ref", default="kan4", help="опорный конфиг для парных тестов")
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
        train_v, val_v = Volumes(TRAIN_DIR), Volumes(VAL_DIR)
        if len(train_v) == 0 or len(val_v) < 2:
            raise RuntimeError("Для обучения нужны тома train и минимум два корректных тома validation")

        test_v = Volumes(TEST_DIR)  # Path.glob безопасно возвращает пустой список, если папки нет.
        if len(test_v) < 2:
            print("[INFO] Независимый test отсутствует или содержит меньше двух томов; основная статистика будет рассчитана по ВСЕМ парам validation.", flush=True)

        names = {k: {v["name"] for v in split.items} for k, split in
                 {"train": train_v, "val": val_v, "test": test_v}.items()}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = names[a] & names[b]
            if overlap:
                print(f"[WARN] одни и те же тома в {a} и {b}: {sorted(overlap)[:5]}", flush=True)

        # eval_pairs.csv оставляем манифестом независимого test для внешних методов.
        if len(test_v) > 1:
            pd.DataFrame(make_pairs(len(test_v), PAIRS_PER_VOLUME), columns=["i", "j"]).assign(
                moving=lambda d: d.i.map(lambda i: test_v[i]["name"]),
                fixed=lambda d: d.j.map(lambda j: test_v[j]["name"])).to_csv(OUT_DIR / "eval_pairs.csv", index=False)
        else:
            print("[INFO] eval_pairs.csv не создан: для независимого test недостаточно томов", flush=True)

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
                run_one(name, CONFIGS[name], seed, (train_v, val_v, test_v), device, n_figs)

        print("[ЭТАП 4/5] Все запуски завершены; test_pairs.csv содержит все пары validation", flush=True)
        print("[ЭТАП 5/5] Готово. Для сводных таблиц выполните запуск с --aggregate.", flush=True)
