

# HitPF ONNX export

Scripts to export trained [HitPF](https://github.com/doloresgarcia/HitPF) models from PyTorch Lightning checkpoints to ONNX, and to check the exported models against PyTorch.

Two models are covered:

- **Clustering:** the GATr-based model that maps hits into a clustering space.
- **Energy regression and PID:** the per-cluster energy correction and particle-ID heads. These are exported as two separate models, one neutral and one charged.

## Repository layout

| Path | Description |
|---|---|
| `clustering_conversion.py` | Exports the clustering model |
| `regression_conversion.py` | Exports the energy regression / PID models (neutral and charged) |
| `validate_regression.py` | Runs PyTorch and ONNX Runtime on the same input and compares the outputs |
| `setup_onnx.sh` | Opens a shell in the Apptainer container |
| `src/` | Model code needed to load the checkpoints (HitPF modules and an adapted GATr) |
| `add_files/` | Precomputed GATr basis tensors loaded by the model |

## Setup

### Environment

The export runs inside an Apptainer image with pinned PyTorch and ONNX versions: [onnxconversion_latest.sif](https://cernbox.cern.ch/s/aMFLkhzRw9KsJcJ).

```bash
./setup_onnx.sh /path/to/onnxconversion_latest.sif
```

The script uses `$APPTAINER_CACHEDIR` if it is set, and `~/.apptainer/cache` otherwise.

### Checkpoints

Checkpoints are not tracked in this repository. Put them in `models/` or pass their path with `--ckpt`.

```bash
mkdir -p models output
```

## Usage

Run all commands from the repository root, inside the container.

### Clustering model

```bash
python clustering_conversion.py \
    --ckpt models/<clustering>.ckpt \
    --outputpath output/
```

This writes `output/clustering_paper.onnx`.

| Input | Shape | Type | Description |
|---|---|---|---|
| `pos_hits_xyz` | `[N, 3]` | float32 | Hit positions |
| `hit_type` | `[N]` | int64 | Hit type |
| `h_scalar` | `[N, 10]` | float32 | Hit features; only the last two columns (e, p) are used |
| `attention_mask` | `[N, N]` | float32 | Attention mask |

Output: `[N, 4]` per hit, made of three clustering coordinates and β.

### Energy regression and PID

```bash
python regression_conversion.py \
    --ckpt models/<regression>.ckpt \
    --output output/energy_correction.onnx
```

This writes two models next to `--output`:

| File | Outputs |
|---|---|
| `energy_correction_neutral.onnx` | `energy`, `neutral_pid_logits` |
| `energy_correction_charged_pid.onnx` | `charged_pid_logits` |

Both models process one cluster at a time and take the same inputs:

| Input | Shape | Type | Description |
|---|---|---|---|
| `hits_points` | `[N, 3]` | float32 | Hit positions |
| `hit_type` | `[N]` | int64 | Hit type class (0–3) |
| `p` | `[N]` | float32 | Hit momentum |
| `e` | `[N]` | float32 | Hit energy |
| `x_global_features` | `[1, 16]` | float32 | Cluster-level features |

The charged model divides `x_global_features[:, 6]` by `x_global_features[:, 3]`, so feature 3 should be positive.

### Validating the regression export

```bash
python validate_regression.py \
    --ckpt models/<regression>.ckpt \
    --neutral-onnx output/energy_correction_neutral.onnx \
    --charged-onnx output/energy_correction_charged_pid.onnx
```

The script runs a random cluster through PyTorch and ONNX Runtime and compares the outputs with `np.allclose` (defaults: `--rtol 1e-4 --atol 1e-5`). With `--save-outputs`, both sets of outputs are also saved to `output/` as `.npy` files.

## Notes

- All exports use ONNX opset 17. The hit dimension `N` is dynamic.
- `clustering_conversion.py` patches onnxscript's GELU lowering before exporting. This works around an onnxscript issue in the container's version.

## Credits

- GATr: [Qualcomm AI Research, geometric-algebra-transformer](https://github.com/Qualcomm-AI-research/geometric-algebra-transformer)
- `src/gatr_v111`: adapted from [PID_GNN](https://github.com/doloresgarcia/PID_GNN/tree/master/src/gatr_v111)
- Model code: [HitPF](https://github.com/doloresgarcia/HitPF)