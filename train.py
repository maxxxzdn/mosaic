"""
Reference training script for Mosaic — single GPU.

This is a faithful *reference* reproduction of the recipe described in
TRAINING.md, not a copy of the internal multi-node pipeline: it uses the same
model code already in this repo (mosaic.py / primitives.py / base.py), the
same optimizer call (torch.optim.Muon with adjust_lr_fn="match_rms_adamw"),
the same direct-state-prediction + CRPS loss, and the same rollout-curriculum
("pushforward") trick used for the later HRES fine-tuning stages — but drops
the internal tensor/sequence-parallel and multi-node distributed machinery,
the W&B logging, and the exact internal data-loading pipeline. Data comes
straight from the public WeatherBench2 zarr stores also used by inference.py.

Requires torch>=2.9 for the native `torch.optim.Muon` optimizer (inference.py
only needs torch>=2.0; this is a training-only requirement).

Examples — see TRAINING.md for the exact per-stage numbers this reproduces:

    # era5 variant, stage 1: ERA5 pretrain from scratch (24h step)
    python train.py --variant era5 --rollout-steps 1 \\
        --zarr gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr \\
        --steps 200000 --lr 1e-3 --warmup-steps 0

    # era5 variant, stage 2: fine-tune on recent data from the released checkpoint
    python train.py --variant era5 --rollout-steps 1 \\
        --zarr gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr \\
        --steps 30000 --lr 1e-4 --weight-decay 1e-3 --warmup-steps 200 \\
        --init-checkpoint checkpoints/era5_best.pt

    # hres variant, rollout-curriculum stage (rollout length 4)
    python train.py --variant hres --rollout-steps 4 \\
        --zarr gs://weatherbench2/datasets/hres_t0/2016-2022-6h-240x121_equiangular_with_poles_conservative.zarr \\
        --steps 7500 --lr 5e-6 --weight-decay 1e-2 --warmup-steps 100 \\
        --init-checkpoint checkpoints/hres_stage_prev.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import zarr

from config import SL_VARS, PL_VARS, ST_VARS, LEVELS
from dataset import NormalizationStats, WeatherMetadata
from mosaic import Transformer, ModelConfig
from base import WeatherModel
from losses import (
    compute_variable_weights,
    compute_latitude_weights,
    compute_weighted_mse,
    compute_weighted_mae,
    compute_weighted_crps,
)
from inference import PRESETS, _load_zarr_times, compute_day_year_progress

VARIABLES = list(SL_VARS) + [f"{var}_{level}" for var in PL_VARS for level in LEVELS]


# ---------------------------------------------------------------------------
# LR schedule — vendored verbatim from forecasting.training.optim (no
# internal dependencies, nothing to adapt).
# ---------------------------------------------------------------------------

def linear_warmup_cosine_annealing_scheduler(
    optimizer: torch.optim.Optimizer,
    total_iterations: int,
    base_lr: float,
    warmup_steps: int = 0,
    warmup_start_lr_ratio: float = 1e-4,
    cosine_eta_min_ratio: float = 1e-6,
):
    eta_min = base_lr * cosine_eta_min_ratio
    scheduler1 = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_lr_ratio if warmup_steps > 0 else 1.0,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_iterations - warmup_steps, eta_min=eta_min
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[scheduler1, scheduler2], milestones=[warmup_steps]
    )


# ---------------------------------------------------------------------------
# Data: random contiguous windows from a public WeatherBench2 zarr store.
# Variable extraction mirrors inference.py's load_initial_state, generalized
# from "history ending at one init time" to "an arbitrary contiguous window".
# ---------------------------------------------------------------------------

class TrajectoryWindowDataset(torch.utils.data.Dataset):
    def __init__(self, zarr_path: str, num_history_steps: int, rollout_steps: int, step_stride: int):
        if zarr_path.startswith('gs://'):
            import gcsfs
            fs = gcsfs.GCSFileSystem(token='anon')
            self.store = zarr.open(fs.get_mapper(zarr_path), mode='r')
        else:
            self.store = zarr.open(zarr_path, mode='r')

        self.times = _load_zarr_times(self.store)
        self.num_history_steps = num_history_steps
        self.window = num_history_steps + rollout_steps
        self.step_stride = step_stride

        longitude = np.asarray(self.store['longitude'])
        latitude_raw = np.asarray(self.store['latitude'])
        self.flip_lat = bool(latitude_raw[0] > latitude_raw[-1])
        self.longitude = longitude
        self.latitude = latitude_raw[::-1].copy() if self.flip_lat else latitude_raw.copy()

        span = (self.window - 1) * step_stride
        self.valid_starts = np.arange(0, len(self.times) - span)
        self.levels_in_store = list(np.asarray(self.store['level'])) if 'level' in self.store else None

    def __len__(self):
        return len(self.valid_starts)

    def _to_lon_lat(self, arr: np.ndarray, dims: list) -> np.ndarray:
        if dims[-2:] == ['latitude', 'longitude']:
            arr = arr.T
        elif dims[-2:] != ['longitude', 'latitude']:
            raise ValueError(f"unexpected dim order: {dims}")
        if self.flip_lat:
            arr = arr[:, ::-1]
        return np.ascontiguousarray(arr)

    def _extract_state(self, t_idx: int) -> np.ndarray:
        n_lon, n_lat = len(self.longitude), len(self.latitude)
        state = np.empty((n_lon, n_lat, len(VARIABLES)), dtype=np.float32)
        ch = 0
        for var in SL_VARS:
            dims = list(self.store[var].attrs.get('_ARRAY_DIMENSIONS', ['time', 'latitude', 'longitude']))
            state[:, :, ch] = self._to_lon_lat(np.asarray(self.store[var][t_idx]), dims)
            ch += 1
        for var in PL_VARS:
            dims = list(self.store[var].attrs.get('_ARRAY_DIMENSIONS', ['time', 'level', 'latitude', 'longitude']))
            spatial_dims = [d for d in dims if d != 'time']
            arr_full = np.asarray(self.store[var][t_idx])
            for level in LEVELS:
                lev_idx = self.levels_in_store.index(level) if self.levels_in_store is not None else LEVELS.index(level)
                arr = arr_full[lev_idx]
                state[:, :, ch] = self._to_lon_lat(arr, spatial_dims[1:] if spatial_dims[0] == 'level' else spatial_dims)
                ch += 1
        return state

    def __getitem__(self, idx):
        start = int(self.valid_starts[idx])
        t_indices = [start + i * self.step_stride for i in range(self.window)]
        trajectory = np.stack([self._extract_state(t) for t in t_indices], axis=0)  # (window, lon, lat, C)
        day_prog, year_prog = compute_day_year_progress(self.times[t_indices[self.num_history_steps - 1]])
        day_year_time = np.array([day_prog, year_prog], dtype=np.float32)
        return torch.from_numpy(trajectory), torch.from_numpy(day_year_time)


# ---------------------------------------------------------------------------
# Model + metadata, mirroring inference.build_model but with an optional
# (rather than required) checkpoint, so stage 1 can start from random init.
# ---------------------------------------------------------------------------

def build_model_and_metadata(variant: str, longitude: np.ndarray, latitude: np.ndarray,
                              init_checkpoint: str | None, device: str):
    preset = PRESETS[variant]

    _ns = np.load(f"data/norm_stats_{variant}.npz")
    norm_stats = NormalizationStats(
        state_mean=torch.from_numpy(_ns['state_mean'].astype(np.float32)),
        state_std=torch.from_numpy(_ns['state_std'].astype(np.float32)),
        residual_mean=torch.from_numpy(_ns['residual_mean'].astype(np.float32)) if 'residual_mean' in _ns else torch.zeros(len(VARIABLES)),
        residual_std=torch.from_numpy(_ns['residual_std'].astype(np.float32)) if 'residual_std' in _ns else torch.ones(len(VARIABLES)),
    )

    _sv = np.load("data/static_vars.npz")
    static_data = torch.from_numpy(_sv['data'].astype(np.float32))
    day_year_delta = torch.tensor([preset.step_stride / 4.0, preset.step_stride / 365.25], dtype=torch.float32)

    metadata = WeatherMetadata(
        variables=VARIABLES,
        static_variables=list(ST_VARS),
        longitude=torch.from_numpy(longitude.astype(np.float32)),
        latitude=torch.from_numpy(latitude.astype(np.float32)),
        static_data=static_data,
        day_year_delta=day_year_delta,
        norm_stats=norm_stats,
    )

    model_config = ModelConfig(
        dim=preset.stage_cfgs[0].dim,
        num_heads=preset.stage_cfgs[0].num_heads,
        variables=VARIABLES,
        static_variables=list(ST_VARS),
        k_neighbors=preset.k_neighbors,
        qk_norm=False,
        rope=True,
        rope_theta=10000,
        sparse_every=1,
        qkv_compress_ratio=1,
        num_history_steps=preset.num_history_steps,
        noise_dim=32,
        rmsnorm_elementwise_affine=False,
        cg_stage_cfgs=preset.stage_cfgs,
        bottleneck_cfg=preset.bottleneck_cfg,
    )

    backbone = Transformer(model_config)
    model = WeatherModel(backbone, metadata).to(device)

    if init_checkpoint is not None:
        ckpt = torch.load(init_checkpoint, map_location='cpu', weights_only=False)
        state_dict = ckpt.get('model_state_dict', ckpt)
        result = model.load_state_dict(state_dict, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in checkpoint: {result.unexpected_keys[:5]}")
        print(f"Initialized from {init_checkpoint} "
              f"({len(state_dict)} keys loaded, {len(result.missing_keys)} buffers re-computed)")
    else:
        print("Random init (no --init-checkpoint given)")

    return model, metadata, preset


# ---------------------------------------------------------------------------
# Direct-state-prediction training step, with the same "pushforward" trick
# used for the rollout-curriculum stages: unroll `rollout_steps - 1` steps
# without gradient tracking to build up context, then take the gradient only
# on the final predicted step against ground truth. rollout_steps=1 is the
# plain single-step case used for stage-1 pretraining and the era5 finetune.
# ---------------------------------------------------------------------------

@torch.no_grad()
def _unroll_context(model, initial_unnorm_state, day_year_time, day_year_delta, norm_stats, rollout_steps, dtype):
    current_unnorm_state = initial_unnorm_state
    current_day_year_time = day_year_time
    for _ in range(rollout_steps - 1):
        norm_state = (current_unnorm_state - norm_stats.state_mean) / norm_stats.state_std
        with torch.amp.autocast('cuda', dtype=dtype):
            norm_next = model(norm_state, current_day_year_time, num_noise_samples=1)
        next_unnorm = (norm_next * norm_stats.state_std + norm_stats.state_mean).unsqueeze(2)
        current_unnorm_state = torch.cat([current_unnorm_state[:, :, 1:], next_unnorm], dim=2)
        current_day_year_time = current_day_year_time + day_year_delta
    return current_unnorm_state, current_day_year_time


def train_step(model, optimizer, batch, norm_stats, day_year_delta, var_weights, lat_weights,
                loss_fn, num_ensemble_members, rollout_steps, device, dtype):
    model.train()
    unnorm_trajectory, day_year_time = batch
    unnorm_trajectory = unnorm_trajectory.to(device, non_blocking=True).unsqueeze(1)  # (B, 1, window, lon, lat, C)
    day_year_time = day_year_time.to(device, non_blocking=True).unsqueeze(1)          # (B, 1, 2)

    num_history_steps = unnorm_trajectory.shape[2] - rollout_steps
    context_state = unnorm_trajectory[:, :, :num_history_steps]
    target = unnorm_trajectory[:, 0, -1]  # (B, lon, lat, C) — loss_fn expects no ensemble/history axis

    if rollout_steps > 1:
        context_state, day_year_time = _unroll_context(
            model, context_state, day_year_time, day_year_delta, norm_stats, rollout_steps, dtype
        )

    norm_state = (context_state - norm_stats.state_mean) / norm_stats.state_std
    with torch.amp.autocast('cuda', dtype=dtype):
        norm_prediction = model(norm_state, day_year_time, num_noise_samples=num_ensemble_members)

    norm_target = (target - norm_stats.state_mean) / norm_stats.state_std
    loss = loss_fn(norm_prediction, norm_target, var_weights, lat_weights)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(PRESETS.keys()))
    parser.add_argument("--zarr", required=True, help="gs:// or local path to a WeatherBench2-format zarr store")
    parser.add_argument("--init-checkpoint", default=None, help="Checkpoint to fine-tune from (omit for random init)")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--rollout-steps", type=int, default=1, help="Unroll length (1 = no rollout curriculum)")
    parser.add_argument("--num-ensemble-members", type=int, default=2)
    parser.add_argument("--loss-type", choices=["mse", "mae", "crps"], default="crps")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--ckpt-dir", default="checkpoints/train_ref")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    preset = PRESETS[args.variant]
    dataset = TrajectoryWindowDataset(
        args.zarr, num_history_steps=preset.num_history_steps,
        rollout_steps=args.rollout_steps, step_stride=preset.step_stride,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=4, persistent_workers=True,
    )

    model, metadata, _ = build_model_and_metadata(
        args.variant, dataset.longitude, dataset.latitude, args.init_checkpoint, args.device
    )
    norm_stats = metadata.norm_stats.to(args.device)
    day_year_delta = metadata.day_year_delta.to(args.device)
    var_weights = compute_variable_weights(VARIABLES).to(args.device)
    lat_weights = compute_latitude_weights(metadata.latitude.to(args.device))
    loss_fn = {"mse": compute_weighted_mse, "mae": compute_weighted_mae, "crps": compute_weighted_crps}[args.loss_type]

    optimizer = torch.optim.Muon(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw",
    )
    scheduler = linear_warmup_cosine_annealing_scheduler(
        optimizer, total_iterations=args.steps, base_lr=args.lr, warmup_steps=args.warmup_steps,
    )

    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    loader_iter = iter(loader)
    running_loss = []

    for step in range(1, args.steps + 1):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        loss = train_step(
            model, optimizer, batch, norm_stats, day_year_delta, var_weights, lat_weights,
            loss_fn, args.num_ensemble_members, args.rollout_steps, args.device, torch.float16,
        )
        scheduler.step()
        running_loss.append(loss.item())

        if step % args.log_every == 0:
            avg = sum(running_loss) / len(running_loss)
            print(f"step {step}/{args.steps}  loss {avg:.4f}  lr {scheduler.get_last_lr()[0]:.2e}")
            running_loss = []

        if step % args.ckpt_every == 0 or step == args.steps:
            ckpt_path = Path(args.ckpt_dir) / f"{step}.pt"
            torch.save({"model_state_dict": model.state_dict(), "step": step}, ckpt_path)
            print(f"saved {ckpt_path}")


if __name__ == "__main__":
    main()
