"""Точка входа: данные -> обучение (или загрузка чекпоинта) -> оценка -> HTML-отчёт.

Примеры запуска:
    python main.py --smoke                     # сквозной тест на синтетике (~2 мин на CPU)
    python main.py                             # полный прогон: Speech Commands + обучение
    python main.py --checkpoint-url <URL>      # взять готовый чекпоинт вместо обучения
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audio import SpecTransform
from src.config import Config, NormStats, smoke_config
from src.data import (
    DenoiseDataset,
    NoiseGenerator,
    SpeechCommandsSource,
    SyntheticSource,
    WaveSource,
    compute_norm_stats,
    load_babble_pool,
)
from src.diffusion import GaussianDiffusion
from src.evaluate import EvalResult, evaluate_model
from src.model import ConditionalUNet
from src.report import ReportContext, build_report
from src.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Диффузионный шумоподавитель речи")
    parser.add_argument("--data-dir", type=str, default="data", help="куда скачивать датасет")
    parser.add_argument("--out-dir", type=str, default="out", help="куда складывать результаты")
    parser.add_argument("--epochs", type=int, default=None, help="переопределить число эпох")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    parser.add_argument(
        "--smoke",
        action="store_true",
        default=os.environ.get("SMOKE", "0") == "1",
        help="быстрый сквозной тест на синтетических данных (также: SMOKE=1)",
    )
    parser.add_argument("--train-manifest", type=str, default="",
                        help="CSV клипов для обучения (из src/selection.py) — вместо Speech Commands")
    parser.add_argument("--val-manifest", type=str, default="",
                        help="CSV клипов для валидации (из src/selection.py)")
    parser.add_argument(
        "--checkpoint-url",
        type=str,
        default=os.environ.get("CHECKPOINT_URL", ""),
        help="URL готового чекпоинта (также: CHECKPOINT_URL)",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="обучать заново, даже если чекпоинт загружен/найден",
    )
    parser.add_argument(
        "--grad-ckpt",
        action="store_true",
        help="gradient checkpointing: меньше памяти GPU (для ~6 ГБ), чуть медленнее",
    )
    parser.add_argument(
        "--num-workers", type=int, default=None,
        help="процессов загрузки данных (по умолчанию 2; на медленных дисках 4–8)",
    )
    return parser.parse_args()


def build_sources(
    cfg: Config, smoke: bool, train_manifest: str = "", val_manifest: str = ""
) -> tuple[WaveSource, WaveSource]:
    """Возвращает (train-источник, val-источник). Скачивание данных происходит здесь."""
    if train_manifest and val_manifest:
        from src.data import ClipManifestSource

        print(f"[data] Манифесты клипов: {train_manifest} | {val_manifest}")
        return (
            ClipManifestSource(Path(train_manifest), cfg.audio, cfg.train.max_train_samples, cfg.train.seed),
            ClipManifestSource(Path(val_manifest), cfg.audio, cfg.train.max_val_samples, cfg.train.seed + 1),
        )
    if smoke:
        print("[data] SMOKE-режим: синтетические сигналы вместо Speech Commands")
        return (
            SyntheticSource(cfg.audio, cfg.train.max_train_samples, seed=cfg.train.seed),
            SyntheticSource(cfg.audio, cfg.train.max_val_samples, seed=cfg.train.seed + 999),
        )
    data_dir = Path(cfg.data_dir)
    print(f"[data] Скачиваю/проверяю Google Speech Commands в {data_dir} ...")
    train_src = SpeechCommandsSource(
        data_dir, "training", cfg.audio, cfg.train.max_train_samples, seed=cfg.train.seed
    )
    val_src = SpeechCommandsSource(
        data_dir, "validation", cfg.audio, cfg.train.max_val_samples, seed=cfg.train.seed + 1
    )
    print(f"[data] train: {len(train_src)} записей, val: {len(val_src)} записей")
    return train_src, val_src


def download_checkpoint(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[model] Скачиваю чекпоинт: {url}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 — URL задаёт сам пользователь
    print(f"[model] Чекпоинт сохранён в {dest}")
    return dest


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return dict(torch.load(path, map_location=device, weights_only=True))
    except (TypeError, pickle.UnpicklingError):
        # torch < 1.13 не знает weights_only, а в torch 1.13 weights-only
        # unpickler слишком примитивен для нашего чекпоинта (падает с
        # "Unsupported operand") — грузим обычным способом; файл свой.
        return dict(torch.load(path, map_location=device))


def collect_eda_specs(
    dataset: DenoiseDataset, transform: SpecTransform, noise_types: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    """По одному примеру грязного спектра на каждый тип шума — для раздела EDA."""
    found: dict[str, torch.Tensor] = {}
    for i in range(len(dataset)):
        sample = dataset[i]
        if sample["noise_type"] not in found:
            found[sample["noise_type"]] = transform.waveform_to_mag(
                sample["noisy_wav"].unsqueeze(0)
            ).squeeze(0)
        if len(found) == len(noise_types):
            break
    return found


def main() -> None:
    args = parse_args()
    cfg = smoke_config() if args.smoke else Config()
    cfg.data_dir, cfg.out_dir = args.data_dir, args.out_dir
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.max_train_samples is not None:
        cfg.train.max_train_samples = args.max_train_samples
    if args.max_val_samples is not None:
        cfg.train.max_val_samples = args.max_val_samples
    if args.grad_ckpt:
        cfg.train.grad_checkpoint = True
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] Устройство: {device}")

    # --- Данные ---
    train_src, val_src = build_sources(cfg, args.smoke, args.train_manifest, args.val_manifest)
    transform = SpecTransform(cfg.audio)

    # --- Чекпоинт: локальный файл или скачивание по URL ---
    ckpt_path = out_dir / "checkpoint.pt"
    loaded_stats: NormStats | None = None
    history: dict[str, list[float]] = {"step": [], "loss": []}
    model_state: dict[str, torch.Tensor] | None = None
    optimizer_state: dict[str, Any] | None = None
    start_epoch = 0
    checkpoint_source = "обучена в этом запуске"

    ckpt: dict[str, Any] = {}
    if args.checkpoint_url:
        ckpt = load_checkpoint(download_checkpoint(args.checkpoint_url, ckpt_path), device)
        checkpoint_source = f"скачана ({args.checkpoint_url})"
    elif ckpt_path.exists() and not args.force_train:
        try:
            ckpt = load_checkpoint(ckpt_path, device)
            checkpoint_source = f"загружена из {ckpt_path}"
        except Exception as exc:  # битый/неподходящий файл — не роняем прогон
            print(f"[model] Не удалось прочитать {ckpt_path} ({exc}); обучаю с нуля")
            ckpt = {}

    if ckpt:
        if ckpt.get("config", {}).get("model") != cfg.to_dict()["model"]:
            print("[model] Чекпоинт от другой конфигурации модели — игнорирую, обучаю с нуля")
            checkpoint_source = "обучена в этом запуске"
        else:
            model_state = ckpt["model_state"]
            optimizer_state = ckpt.get("optimizer_state")
            if "stats" in ckpt:
                loaded_stats = NormStats.from_dict(ckpt["stats"])
            history = ckpt.get("history", {"step": [], "loss": []})
            # Старые чекпоинты без поля epoch считаем полностью обученными.
            start_epoch = int(ckpt.get("epoch", cfg.train.epochs))

    # --- Статистики нормализации (из чекпоинта, иначе считаем по train-подвыборке) ---
    if loaded_stats is not None:
        stats = loaded_stats
        print(f"[data] Статистики нормализации взяты из чекпоинта: {stats}")
    else:
        print("[data] Считаю статистики нормализации по обучающей подвыборке...")
        stats = compute_norm_stats(train_src, transform, cfg.train.stats_samples)
        print(f"[data] mean={stats.mean:.4f}, std={stats.std:.4f}")

    noise_gen = NoiseGenerator(
        cfg.audio,
        noise_types=cfg.train.noise_types,
        snr_min_db=cfg.train.snr_min_db,
        snr_max_db=cfg.train.snr_max_db,
        babble_pool=load_babble_pool(train_src) if "babble" in cfg.train.noise_types else [],
    )
    val_noise_gen = NoiseGenerator(
        cfg.audio,
        noise_types=cfg.train.noise_types,
        snr_min_db=cfg.train.snr_min_db,
        snr_max_db=cfg.train.snr_max_db,
        babble_pool=noise_gen.babble_pool,
    )
    train_ds = DenoiseDataset(train_src, transform, noise_gen, stats, seed=cfg.train.seed)
    val_ds = DenoiseDataset(val_src, transform, val_noise_gen, stats, seed=cfg.train.seed + 777)

    # --- Модель и диффузия ---
    model = ConditionalUNet(
        base_channels=cfg.model.base_channels,
        channel_multipliers=cfg.model.channel_multipliers,
        time_dim=cfg.model.time_dim,
        num_res_blocks=cfg.model.num_res_blocks,
        grad_checkpoint=cfg.train.grad_checkpoint,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] ConditionalUNet, параметров: {n_params / 1e6:.2f} млн")
    diffusion = GaussianDiffusion(cfg.diffusion, device)

    train_minutes_report: float | None = None
    if model_state is not None:
        model.load_state_dict(model_state)

    if start_epoch >= cfg.train.epochs:
        if model_state is not None:
            print(f"[model] Обучение уже завершено ({start_epoch} эпох) — сразу оценка")
    else:
        if start_epoch > 0:
            print(f"[model] Возобновляю обучение: сделано {start_epoch}/{cfg.train.epochs} эпох")

        def _save_ckpt(
            m: torch.nn.Module,
            opt: torch.optim.Optimizer,
            done_epochs: int,
            hist: dict[str, list[float]],
        ) -> None:
            torch.save(
                {
                    "model_state": m.state_dict(),
                    "stats": stats.to_dict(),
                    "config": cfg.to_dict(),
                    "history": hist,
                    "epoch": done_epochs,
                    "optimizer_state": opt.state_dict(),
                },
                ckpt_path,
            )
            print(f"[model] Эпоха {done_epochs}/{cfg.train.epochs} — чекпоинт сохранён")

        t0 = time.time()
        history = train_model(
            model, diffusion, train_ds, cfg.train, device,
            start_epoch=start_epoch, history=history,
            optimizer_state=optimizer_state, on_epoch_end=_save_ckpt,
        )
        train_minutes_report = (time.time() - t0) / 60.0
        print(f"[model] Обучение заняло {train_minutes_report:.1f} мин")

    # --- Оценка ---
    print(f"[eval] Оценка на {min(cfg.train.max_val_samples, len(val_ds))} примерах ({args.sampler})...")
    result: EvalResult = evaluate_model(
        model,
        diffusion,
        val_ds,
        transform,
        stats,
        cfg.audio,
        device,
        max_samples=cfg.train.max_val_samples,
        sampler=args.sampler,
        n_examples=4,
    )
    overall = result.overall()
    print(
        f"[eval] ΔSNR={overall['snr_delta']:+.2f} дБ, "
        f"ΔSI-SDR={overall['sisdr_delta']:+.2f} дБ (n={int(overall['n'])})"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps({"overall": overall, "by_noise_type": result.by_noise_type()},
                   indent=2, ensure_ascii=False)
    )

    # --- Отчёт ---
    eda_specs = collect_eda_specs(val_ds, transform, cfg.train.noise_types)
    ctx = ReportContext(
        cfg=cfg,
        stats=stats,
        history=history,
        result=result,
        eda_specs=eda_specs,
        sampler=args.sampler,
        smoke=args.smoke,
        n_train=len(train_ds),
        n_val=len(val_ds),
        train_minutes=train_minutes_report,
        device=str(device),
        checkpoint_source=checkpoint_source,
    )
    report_path = out_dir / "report.html"
    report_path.write_text(build_report(ctx), encoding="utf-8")
    cfg.save(out_dir / "config.json")
    print(f"[done] Отчёт: {report_path.resolve()}")


if __name__ == "__main__":
    main()
