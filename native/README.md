# Native runtime assets

The release includes the two Linux x86-64 libraries used in the MI355X runs,
their source and build records. The host supplies HIP and RPP. The VA-API
bundle is installed separately into this tree.

| Path | What | Identity |
| --- | --- | --- |
| `bridge/libjepa_rocdecode_rpp.so` | rocDecode + RPP bridge used by `decode.py` | `rpp_build_capabilities.json` (`library_sha256`) |
| `bridge/source/rocdecode_rpp.cpp`, `silence_rocdecode_cout.h` | Bridge source the library was built from | `source_sha256` in the same record |
| `rocdecode/lib/librocdecode.so.1.5.0` (+ `.so.1` symlink) | Patched rocDecode 1.5.0 for MI355X | `rocdecode_sha256` in the record |
| `rocdecode/patches/*.patch` | The two MI355X patches applied to rocDecode 1.5.0 | — |
| `rocdecode-source/` | API headers and sample decoder utilities (ROCm 7.2.0) | — |
| `vaapi-amdgpu-7.2/root/` | Installation directory for the AMD VA-API libraries | `vaapi-runtime.json` |

## Install the VA-API bundle

Extract the five AMD packages listed in `vaapi-runtime.json`. Run the following
from the repository root with Bash, jq, curl and dpkg-deb installed. Each
package is checked against its recorded digest before extraction.

```bash
(
  set -euo pipefail
  bundle=native/vaapi-amdgpu-7.2
  mkdir -p "$bundle/packages" "$bundle/root"
  jq -r '.packages[] | [.url, .filename, .sha256] | @tsv' native/vaapi-runtime.json |
    while IFS=$'\t' read -r url name digest; do
      pkg="$bundle/packages/$name"
      curl --fail --location --output "$pkg" "$url"
      printf '%s  %s\n' "$digest" "$pkg" | sha256sum --check --status
      dpkg-deb --extract "$pkg" "$bundle/root"
    done
)
```

## How the library is found

`decode._load_library` loads `rocdecode/lib/librocdecode.so.1` with
`RTLD_GLOBAL` first and then the bridge, so the bridge's `librocdecode.so.1`
dependency binds to the repo-local copy by soname. In addition the bridge's
`DT_RPATH` was rewritten in place from the original checkout path to
`$ORIGIN/../rocdecode/lib:/opt/rocm-7.2.0/lib` (`readelf -d` shows it).
Build-tree `__FILE__` strings used only in error messages were sanitized to
`/path/to/your/le-vjepa-scaling/...`; they are informational, not load paths.

The Python stack uses PyTorch wheels built for ROCm 7.14, while this bridge
was compiled against ROCm 7.2.0. `librpp.so.2` and `libamdhip64.so.7` were
resolved from the node's ROCm 7.2.0 installation (`/opt/rocm-7.2.0/lib`,
second RPATH entry) in the recorded environment. This combination must be
revalidated on a new target system. `libva.so.2`,
`libva-drm.so.2` and the `radeonsi` VA driver come from the bundle under
`vaapi-amdgpu-7.2/root/opt/amdgpu/lib/x86_64-linux-gnu`, which
`submit.slurm` puts on `LD_LIBRARY_PATH` / `LIBVA_DRIVERS_PATH`.

## Rebuilding (only when the bridge or rocDecode must change)

On a compute node with `/opt/rocm-7.2.0`:

```bash
R=$(pwd)   # repository root
export ROCM_PATH=/opt/rocm-7.2.0
UTILS=$R/native/rocdecode-source/utils
TRI=$(grep -lE '\bTRIANGULAR\b\s*(=|,|})' /opt/rocm-7.2.0/include/rpp/*.h | wc -l)
$ROCM_PATH/bin/hipcc -DJEPA_RPP_HAS_TRIANGULAR=$([ "$TRI" -gt 0 ] && echo 1 || echo 0) -O3 -DNDEBUG -std=c++17 -fPIC -shared -pthread \
  -DGPU_SUPPORT=1 -DRPP_BACKEND_HIP=1 -DHIP_COMPILE=1 -include $R/native/bridge/source/silence_rocdecode_cout.h \
  -I$ROCM_PATH/include -I$R/native/rocdecode-source/api -I$UTILS -I$UTILS/rocvideodecode \
  $R/native/bridge/source/rocdecode_rpp.cpp $UTILS/rocvideodecode/roc_video_dec.cpp $UTILS/colorspace_kernels.cpp \
  -L$R/native/rocdecode/lib -l:librocdecode.so.1.5.0 -Wl,--disable-new-dtags \
  -Wl,-rpath,'$ORIGIN/../rocdecode/lib' -Wl,-rpath,$ROCM_PATH/lib -lrpp -lamdhip64 \
  -o $R/native/bridge/libjepa_rocdecode_rpp.so
```

Then update `library_sha256`, `source_sha256`, `triangular_symbol_available`
and the RPP header hashes in `bridge/rpp_build_capabilities.json`;
`decode.verify_native_assets()` refuses a library that does not match its
record. The patched rocDecode is rebuilt from the ROCm 7.2.0 `rocDecode`
sources with the patches in `rocdecode/patches/` applied
(`cmake -DROCDECODE_ENABLE_HOST_DECODER=OFF -DROCDECODE_ENABLE_ROCPROFILER_REGISTER=OFF`,
install component `runtime`).
