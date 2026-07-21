# Training Details

This page answers the questions we get most often: how the two released
checkpoints (`era5`, `hres`) were trained, what the Muon optimizer configuration
looks like (including how 1D parameters are handled), and what the loss curves
look like. Everything below is read directly off the internal training configs
(`experiments/configs/*.py`) and the corresponding Weights & Biases run logs —
no numbers are reconstructed from memory or approximated.

## Optimizer

Training uses **[`torch.optim.Muon`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)**
(PyTorch's native implementation of Keller Jordan's [Muon](https://kellerjordan.github.io/posts/muon/)),
applied to `model.parameters()` directly:

```python
optimizer = torch.optim.Muon(
    model.parameters(),
    lr=config.lr,
    weight_decay=config.weight_decay,
    adjust_lr_fn="match_rms_adamw",
)
```

with the library defaults `momentum=0.95`, `nesterov=True`, `ns_steps=5` (quintic
Newton–Schulz coefficients `(3.4445, -4.7750, 2.0315)`).

**A note on 1D parameters.** Muon orthogonalizes 2D weight updates via
Newton–Schulz iteration; PyTorch's implementation actually raises a `ValueError`
if it is handed any parameter with `ndim != 2`, so in general a second optimizer
(typically AdamW) is needed for biases, embeddings, and norm scale/shift terms.
Mosaic sidesteps this rather than solving it: every `nn.Linear` in the backbone
is created with `bias=False`, and every `RMSNorm` is instantiated with
`elementwise_affine=False` (see `rmsnorm_elementwise_affine: bool = False` in the
production stage configs). The result is that **the model has zero trainable
1D/0D parameters** — every parameter is genuinely a 2D matrix — so `torch.optim.Muon`
is applied to the entire model with no AdamW branch at all. This was a deliberate
architectural choice, not an omission.

`adjust_lr_fn="match_rms_adamw"` rescales the orthogonalized update by
`0.2·√(max(A,B))` for a matrix of shape `(A,B)`, instead of Keller Jordan's
original `√max(1, A/B)`. The practical effect is that the `lr`/`weight_decay`
values below can be (and were) reused as-is from AdamW-tuned runs, rather than
re-tuned specifically for Muon.

Learning rate follows a linear-warmup-then-cosine-annealing schedule
(`linear_warmup_cosine_annealing_scheduler`), configured per training stage.

## Training pipeline

### `era5` variant

Two stages, chained by `init_from_checkpoint`:

| Stage | Config | Init from | Iterations | LR | Weight decay | Warmup |
|---|---|---|---:|---:|---:|---:|
| 1 — Pretrain | `pretrain24h.py` | random init | 200,000 | 1e-3 → cosine decay | — | — |
| 2 — Fine-tune | `finetune24h_1.py` | `checkpoints/pretrain24h/best.pt` | 30,000 | 1e-4 | 1e-3 | 200 steps |

The shipped checkpoint (`checkpoints/finetune24h_1.tar.gz` → `finetune24h_1/1_best.pt`)
is the stage-2 run. Batch size 2 per GPU, `optimizer = "Muon"` in both stages.

Several sibling configs exist in the repo (`finetune24h.py`, `continue24h.py`,
`finetune24h_34.py`/`_68.py`, `finetune24h_fullrollout.py`,
`finetune24h_1_from_continue.py`) — these are parallel ablations and
rollout-length curriculum experiments branched from the same `pretrain24h`
checkpoint, not part of the lineage behind the released weights.

### `hres` variant

Two stages — a straight pretrain-then-finetune, no intermediate bridge:

| Stage | Config | Init from | Iterations |
|---|---|---|---:|
| 1 — ERA5 pretrain (6h step) | exact config name not yet confirmed | random init | 200,000 |
| 2 — HRES fine-tune | `finetune_15deg_norm.py` | stage-1 checkpoint | staged by rollout length: 1-step ×40,000, 2-step ×10,000, 4-step ×7,500, 8-step ×5,000, 12-step ×2,500 |

Stage 2's per-rollout-length schedule (`finetune_15deg_norm.py`):

| Rollout length | Iterations | LR | Weight decay |
|---:|---:|---:|---:|
| 1  | 40,000 | 1e-4 | 1e-4 |
| 2  | 10,000 | 1e-5 | 1e-3 |
| 4  |  7,500 | 5e-6 | 1e-2 |
| 8  |  5,000 | 1e-6 | 1e-2 |
| 12 |  2,500 | 1e-6 | 1e-2 |

Each rollout stage uses a 100-step warmup. The shipped checkpoint
(`checkpoints/finetune_15deg_norm.tar.gz` → `finetune_15deg_norm/12_best.pt`) is
the final (12-step rollout) point of stage 2. An earlier `continue_15deg.py`
config exists in the repo but was an abandoned branch, not part of this
lineage.

## Loss curves

Real train/val loss for the `era5` variant, pulled from the Weights & Biases run
history (`weather-forecasting` project) behind stage 1 (`pretrain24h.py`) and
stage 2 (`finetune24h_1.py`):

![ERA5 variant training loss](figures_weather/training_loss_era5.png)

Blue is the (EMA-smoothed) per-step training loss; the raw per-step signal is
plotted faintly underneath. Orange is validation loss from periodic evaluation.
The dashed line marks the stage-1 → stage-2 transition; stage 2 is initialized
from stage 1's best checkpoint, so the x-axis is a concatenation of two separate
training runs, not one continuous run. Periodic val-loss values (paired with the
smoothed train loss at the same steps) are in
[`training_logs/era5_stage1_pretrain24h_val.csv`](training_logs/era5_stage1_pretrain24h_val.csv)
and
[`training_logs/era5_stage2_finetune24h_1_val.csv`](training_logs/era5_stage2_finetune24h_1_val.csv).

Real train/val loss for the `hres` variant, stage 1 (ERA5 pretrain, 6h step) and
stage 2 (`finetune_15deg_norm.py`, rollout curriculum):

![HRES variant training loss](figures_weather/training_loss_hres.png)

Raw values are in
[`training_logs/hres_stage1_pretrain6h_val.csv`](training_logs/hres_stage1_pretrain6h_val.csv)
and
[`training_logs/hres_stage2_finetune_15deg_norm_val.csv`](training_logs/hres_stage2_finetune_15deg_norm_val.csv).
Note the visible jumps in the (blue) train-loss curve at each rollout-length
boundary (1→2→4→8→12): that's an artifact of the loss being accumulated over a
longer unrolled sequence at each stage, not a regression — validation loss,
which is what's actually used to pick checkpoints, stays flat/improves across
the transition.

## Reproducing

[`train.py`](train.py) is a single-GPU reference implementation of the recipe
above: same model code already in this repo (`mosaic.py`/`primitives.py`/`base.py`),
the same `torch.optim.Muon` call, the same direct-state-prediction + CRPS loss
(vendored in [`losses.py`](losses.py)), and the same rollout-curriculum
("pushforward") trick used for the HRES stages — reading data straight from
the public WeatherBench2 zarr stores also used by `inference.py`. It drops the
internal multi-node / tensor-parallel machinery and W&B logging, so it isn't a
byte-for-byte copy of the runs behind the released checkpoints, but it's real,
runnable code, not just a description of one. See the script's docstring for
example invocations matching the stages above. Requires `torch>=2.9` (for the
native `torch.optim.Muon`); everything else is inference's existing
`requirements.txt`.
