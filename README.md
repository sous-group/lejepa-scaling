# LeVJEPA Scaling

Pretraining code for the LeVJEPA scaling experiments with ViT-S, ViT-B, ViT-L,
ViT-H, and ViT-G encoders, trained on eight AMD Instinct MI355X GPUs.

Paper: [Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning](https://arxiv.org/abs/2612.06223).

Data conversion tools are in
[lejepa-scaling-data](https://github.com/sous-group/lejepa-scaling-data).
Checkpoints are available on
[Hugging Face](https://huggingface.co/sous-group/lejepa-scaling).

## Method

Each optimizer update uses a global batch of 1,024 clips drawn from BVD-V-55M,
PE-Video, Kinetics-710, and Something-Something V2 with a 70/15/10/5 mixture.
Each clip contains 16 frames at 8 fps and provides one 224 x 224 global crop
and six 96 x 96 local crops.

The encoder uses block-causal attention, three-axis RoPE, a CLS token, and a
95% token-drop rate during training. The objective averages the six
global/local projection MSE losses and adds SIGReg with weight 0.06.
Muon updates two-dimensional
parameters; AdamW updates the remaining parameters. The encoder EMA is updated
after every optimizer step with decay 0.99.

All five runs use 299,362 optimizer updates: 9,330 warmup updates, a stable
phase through update 272,147, and 27,215 cooldown updates. Full-state
checkpoints are saved every 5,000 updates and at the endpoint. Validation uses
40 fixed mixed held-out batches at the same interval and at the endpoint.

| Model | Width | Blocks | Heads | Encoder parameters | Configuration |
| --- | ---: | ---: | ---: | ---: | --- |
| ViT-S | 384 | 12 | 6 | 21,590,016 | [`configs/vit-s.yaml`](configs/vit-s.yaml) |
| ViT-B | 768 | 12 | 12 | 85,647,360 | [`configs/vit-b.yaml`](configs/vit-b.yaml) |
| ViT-L | 1,024 | 24 | 16 | 303,099,904 | [`configs/vit-l.yaml`](configs/vit-l.yaml) |
| ViT-H | 1,280 | 32 | 16 | 630,666,240 | [`configs/vit-h.yaml`](configs/vit-h.yaml) |
| ViT-G | 1,408 | 40 | 16 | 1,011,094,016 | [`configs/vit-g.yaml`](configs/vit-g.yaml) |

The checkpoint inventory also includes ViT-T. Its
[recovered configuration](checkpoints/vit-t.yaml) describes the weights;
the launcher supports the five presets above.

## Installation

Run the following from the repository root. The recorded environment uses
CPython 3.12.13 and PyTorch 2.14.0 built for ROCm 7.14:

```bash
uv venv --python 3.12.13 .venv
uv pip install --python .venv/bin/python -r requirements_frozen.txt \
  --index https://repo.amd.com/rocm/whl-multi-arch/ \
  --index https://download.pytorch.org/whl/rocm7.14 \
  --index-strategy unsafe-best-match
```

The native video decoder was built against ROCm 7.2.0 and expects HIP and RPP
under `/opt/rocm-7.2.0`. Install its AMD VA-API dependencies using the
[native runtime instructions](native/README.md). This mixed ROCm 7.14/7.2
environment needs validation on the target cluster. The release has been
checked on CPU; AMD execution has not been revalidated.

[`requirements_frozen.txt`](requirements_frozen.txt) records the Python
packages; [`pyproject.toml`](pyproject.toml) lists direct dependencies.

## Data

Training reads indexed H.264 Lance stores listed in
[`manifest.json`](assets/frozen_full_bvd_e2/manifest.json). Source videos and
converted datasets are not included. Follow the data repository's
[pretraining preparation instructions](https://github.com/sous-group/lejepa-scaling-data#pretraining-indexes)
to build indexed stores, source-disjoint splits, and a new manifest on CPU.

Four historical validation arrays are included. The data preparation command
generates these eight training indexes and matching validation arrays:

```text
assets/prepared/{bvd,pe,k710,ssv2}/sources.npy
assets/prepared/{bvd,pe,k710,ssv2}/slots.npy
```

Use a new directory such as `assets/prepared/` for generated indexes. Set
`data.manifest` in your YAML to its `manifest.json`, and update the data-root
and store paths. The generated manifest pins your actual catalogs and splits;
changing paths in the historical manifest alone is insufficient. Historical
validation arrays can be reused only with matching source IDs and shard rows.
The job bootstrap verifies the pinned hashes before launching training.

## Inspect a configuration on CPU

A dry run prints the resolved recipe, schedule, checkpoint policy, and Slurm
command. It requires NumPy and PyYAML, but no GPU or training data:

```bash
uv run --no-project --python 3.12 \
  --with numpy==2.5.3 --with pyyaml==6.0.3 \
  python run.py train \
  --config configs/vit-b.yaml \
  --name vit-b \
  --dry-run
```

[`config.yaml`](config.yaml) defaults to ViT-B. W&B is disabled and Slurm
chooses the node unless `--node` is supplied.

## Training

After preparing the data and native runtime, set the partition and resources
in your YAML configuration. The defaults request one node with eight MI355X
GPUs, 16 CPUs per rank, and 2 TB of memory.

Run the repository audit and submit a smoke job:

```bash
export LE_VJEPA_SCALING_PYTHON="$PWD/.venv/bin/python"

"$LE_VJEPA_SCALING_PYTHON" run.py audit

"$LE_VJEPA_SCALING_PYTHON" run.py smoke \
  --config configs/vit-b.yaml \
  --name vit-b-smoke \
  --submit
```

The smoke job checkpoints and requeues at update 33, verifies recovery, and
stops at update 66. Check that `smoke-summary.json` in its output directory
reports `"status": "passed"` before submitting the full run on the same GPU
type and batch size:

```bash
"$LE_VJEPA_SCALING_PYTHON" run.py train \
  --config configs/vit-b.yaml \
  --name vit-b \
  --submit
```

To resume a run made with this release, use its matching configuration and
manifest and choose a new output directory:

```bash
"$LE_VJEPA_SCALING_PYTHON" run.py resume \
  --checkpoint /path/to/your/checkpoint.pt \
  --config configs/vit-b.yaml \
  --name vit-b-resume \
  --output /path/to/your/new-output \
  --submit
```

Original campaign checkpoints cannot be resumed directly with this release:
the checkpoint format identifier and manifest paths changed during cleanup.
Their EMA weights can still be loaded as shown below.

## Checkpoints

The [checkpoint inventory](checkpoints/README.md) lists the ViT-T/S/B/L/H/G
series, update counts, and SHA-256 digests. Weight files are not included in
this repository.

For inference from a trusted full-state checkpoint, load only the EMA encoder:

```python
import torch

from model import build_encoder

state = torch.load(
    "/path/to/your/cooled-final.pt",
    map_location="cpu",
    mmap=True,
    weights_only=False,
)
with torch.device("meta"):
    encoder = build_encoder(state["config"]["model"])
encoder.load_state_dict(
    state["ema"]["parameters"],
    strict=True,
    assign=True,
)
encoder.requires_grad_(False).eval()
```

In evaluation mode, `encoder(video)[:, 0]` returns the CLS embedding. Inputs
have shape `[batch, 3, frames, height, width]`; scale RGB to `[0, 1]` and use
the channel mean and standard deviation in the training configuration.

## Tests

With the environment installed:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python run.py audit
```

CPU tests cover the model, sampling, optimizer, checkpoint recovery, and
launch planning. Reference parity tests require the original source files via
`LE_VJEPA_SCALING_REFERENCE_REPO`; they skip when those files are absent.
GPU tests require the AMD runtime and training data.

## License

The training wrapper and native bridge use the [MIT License](LICENSE).
Adapted and vendored components retain their upstream terms:

- Meta V-JEPA-derived encoder code: CC BY-NC 4.0;
- LeVJEPA projector and SIGReg-derived code: MIT;
- vendored AMD rocDecode source and binary: MIT, including AMD's standards
  notice.

See [`NOTICE`](NOTICE) and [`LICENSES/`](LICENSES/) for component attribution,
license texts, and dependency terms. Dataset licenses apply separately.

## Citation

```bibtex
@misc{liu2026scaling,
  title   = {{Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning}},
  author  = {Liu, Andy Zeyi and Sun, Haoran and Devre, Yagiz and Kuhn, Lukas and
             Li, Michael and Maes, Lucas and Baker, Lucas and Balestriero, Randall and
             Sous, John},
  year    = {2026},
  eprint  = {2612.06223},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url     = {https://arxiv.org/abs/2612.06223}
}
```
