# Pretraining checkpoints

Released ViT-S/B/L/H/G pretraining and robotics checkpoints are available on
[Hugging Face](https://huggingface.co/sous-group/lejepa-scaling).

The `output_1101` campaign produced five full-state checkpoint series. The later `output_1101_tiny` run added ViT-T. Each series contains 59 periodic saves, every 5,000 updates from 5,000 through 295,000, and a cooled endpoint at 299,362. The 360 rows in the inventory identify the update, training phase, archive-relative filename, byte size and SHA-256 of each distinct save. The weight files are held separately from the source repository. [Full checkpoint index](index.tsv)

| Model | Archive directory under `le-vjepa-scaling/outputs/` | Endpoint saved (UTC) | SHA-256 prefix |
| --- | --- | --- | --- |
| ViT-T | `output_1101_tiny/vit-t/checkpoints/` | 2026-10-29 23:18 | `40973bf6372f` |
| ViT-S | `output_1101/vit-s/checkpoints/` | 2026-10-14 15:14 | `42f75746aa5d` |
| ViT-B | `output_1101/vit-b/checkpoints/` | 2026-10-14 05:48 | `0057f8b1f025` |
| ViT-L | `output_1101/vit-l/checkpoints/` | 2026-10-14 23:43 | `ed9e8fafb7d4` |
| ViT-H | `output_1101/vit-h/checkpoints/` | 2026-10-16 06:54 | `da78c4e44c4f` |
| ViT-G | `output_1101/vit-g/checkpoints/` | 2026-10-17 07:51 | `09debc13d896` |

Each endpoint is named `cooled-final.pt`. In all six archived directories, `last.pt` is a hard link to that file. Save times come from the checkpoint payloads. Each ViT-T checkpoint records a 192-wide encoder with 12 blocks, 3 heads and 5,486,592 parameters. Its runtime directory is absent from this backup. The recovered configuration is provided for interpreting the weights. The preserved S/B/L/H/G launcher accepts those five presets. [ViT-T configuration recovered from the endpoint](vit-t.yaml)

## Verification

Each inventory row was checked against the file's embedded configuration, committed update, phase, manifest identity and retained filename. The six endpoint digests were computed from the backup files. The five `output_1101` endpoint digests also match the October 17 archive audit.

In the TSV, `archive-audit` means the digest was transcribed from that audit and the current byte size was checked. `archive-audit+local` also includes a fresh matching digest. `local` identifies a fresh digest without an archived checksum to compare against. This applies to the 60 ViT-T files and the repaired **ViT-S update 280,000**. The October 17 audit explicitly excluded that intermediate file. Its current ZIP passed the CRC check, and its identity with the original training output is unconfirmed.

## Load the EMA encoder

For a trusted full-state checkpoint from this archive, load the model configuration and the separate EMA parameter dictionary. Memory mapping keeps the optimizer tensors off the working set when only the encoder is needed.

```python
import torch
from model import build_encoder

state = torch.load("cooled-final.pt", map_location="cpu", mmap=True, weights_only=False)
with torch.device("meta"):
    encoder = build_encoder(state["config"]["model"])
encoder.load_state_dict(state["ema"]["parameters"], strict=True, assign=True)
encoder.requires_grad_(False).eval()
```

In evaluation mode, `encoder(video)[:, 0]` returns the CLS embedding for a normalized float tensor of shape `[batch, 3, frames, height, width]`. The online encoder and projector are stored together in `state["model"]`. All six endpoints passed strict loading of both the online model and the EMA encoder on CPU.
