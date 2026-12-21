#!/bin/bash
# Download the G1-retargeted LAFAN1 motions and the G1 description, then build the MJCF asset; set up RP1 from
# RoboParty's rp1_description (meshes) and assets/rp1_28dof_mjlab (capsule-collision MJCF).
# LAFAN1 (Ubisoft La Forge) is CC BY-NC-ND 4.0; the Unitree G1 description is BSD-3-Clause.
set -euo pipefail
cd "$(dirname "$0")/.."
HF_REV=ce1572906efe6157840e8474d5a0d7aa87481e74   # Hugging Face dataset revision (pinned)
HF=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
API=https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/$HF_REV
fetch() { curl -fsSL --retry 5 --retry-delay 3 --retry-all-errors "$@" || { echo "download failed: ${*: -1}" >&2; exit 1; }; }
list() {
  local out
  out=$(fetch "$API/$1" | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]") &&
    [ -n "$out" ] || { echo "listing failed: $API/$1" >&2; exit 1; }
  echo "$out"
}
mkdir -p data/lafan1_g1 data/g1_description/meshes
CLIPS=$(list g1); MESHES=$(list robot_description/g1/meshes)
for f in $CLIPS; do fetch -o "data/lafan1_g1/$(basename "$f")" "$HF/resolve/$HF_REV/$f"; done
fetch -o data/g1_description/g1_29dof_rev_1_0.urdf "$HF/resolve/$HF_REV/robot_description/g1/g1_29dof_rev_1_0.urdf"
for f in $MESHES; do fetch -o "data/g1_description/meshes/$(basename "$f")" "$HF/resolve/$HF_REV/$f"; done
n=$(ls data/lafan1_g1 | wc -l)
echo "motions: $n clips"
[ "$n" -eq 40 ] || { echo "expected 40 LAFAN1 clips, got $n" >&2; exit 1; }
uv run python tools/urdf_to_mjcf.py

RP1=19081d6f9fd5b613a304a7749f5886b30eb7a022  # github.com/Roboparty/rp1_description
mkdir -p data/rp1_28dof_mjlab/meshes
fetch "https://codeload.github.com/Roboparty/rp1_description/tar.gz/$RP1" |
  tar -xz -C data/rp1_28dof_mjlab/meshes --strip-components=2 "rp1_description-$RP1/meshes"
cp assets/rp1_28dof_mjlab/rp1_28dof.xml data/rp1_28dof_mjlab/
echo "RP1: $(ls data/rp1_28dof_mjlab/meshes | wc -l) meshes"

UM=1a37b051a10be723405b7ed6dc839361af036d88  # github.com/unitreerobotics/unitree_mujoco: G1 of tools/diversity
mkdir -p data/unitree_mujoco_g1
fetch "https://codeload.github.com/unitreerobotics/unitree_mujoco/tar.gz/$UM" |
  tar -xz -C data/unitree_mujoco_g1 --strip-components=3 "unitree_mujoco-$UM/unitree_robots/g1"

# Pretrained checkpoints (trained by the PartyMimic authors, published in the canonical repository
# github.com/Roboparty/PartyMimic at a pinned commit). Only the files are fetched; they are not tracked here.
CK=ac099bf832ac4018fda3bcf0067480797e223c53
mkdir -p checkpoints
fetch_ckpt() {
  local name="$1" want="$2" dst="checkpoints/$1"
  if [[ -s "$dst" && "$(sha256sum "$dst" | cut -d' ' -f1)" == "$want" ]]; then
    echo "checkpoint $name: present"; return 0
  fi
  curl -sfL -o "$dst.part" "https://raw.githubusercontent.com/Roboparty/PartyMimic/$CK/checkpoints/$name" \
    || { rm -f "$dst.part"; echo "ERROR: cannot download checkpoint $name" >&2; return 1; }
  [[ "$(sha256sum "$dst.part" | cut -d' ' -f1)" == "$want" ]] \
    || { rm -f "$dst.part"; echo "ERROR: checksum mismatch for checkpoint $name" >&2; return 1; }
  mv "$dst.part" "$dst"; echo "checkpoint $name: downloaded"
}
fetch_ckpt g1_mlp.pt  0ea7ee91901c123a9768e17783e09e6c18c9c5193ed26a687db1ba01e2123f4b
fetch_ckpt rp1_mlp.pt a60dc78d3b09a38e64c07b85abac004a771867d270a0494629601c15f182afef

# RP1 + DH116S (upstream --robot rp1h --grip): ~200 MB of meshes and its policy, published in the canonical repository
# at a pinned commit and NOT needed by the default G1 / RP1 setup, so it is opt-in: `tools/download_data.sh rp1h`
# (or PM_RP1H=1). Only the files are fetched; they are not tracked here. assets/rp1_dh116s/SHA256SUMS lists every
# fetched file with its checksum (the MJCF / URDF / deployment yaml next to them are tracked).
if [[ "${1:-}" == "rp1h" || "${PM_RP1H:-0}" == "1" ]]; then
  DH=b8836053acb2f096477b896dd5231e498f073aa9  # github.com/Roboparty/PartyMimic upstream/main at the 2026-12 merge
  while read -r want path; do
    [[ -n "$want" ]] || continue
    if [[ -s "$path" && "$(sha256sum "$path" | cut -d' ' -f1)" == "$want" ]]; then continue; fi
    mkdir -p "$(dirname "$path")"
    curl -sfL --retry 5 --retry-delay 3 --retry-all-errors -o "$path.part" \
      "https://raw.githubusercontent.com/Roboparty/PartyMimic/$DH/$path" \
      || { rm -f "$path.part"; echo "ERROR: cannot download $path" >&2; exit 1; }
    [[ "$(sha256sum "$path.part" | cut -d' ' -f1)" == "$want" ]] \
      || { rm -f "$path.part"; echo "ERROR: checksum mismatch for $path" >&2; exit 1; }
    mv "$path.part" "$path"
  done < assets/rp1_dh116s/SHA256SUMS
  echo "rp1_dh116s: $(find assets/rp1_dh116s/meshes -name '*.STL' | wc -l) meshes, $(ls checkpoints/rp1_dh116s.pt checkpoints/rp1_dh116s.onnx | wc -l) policy files"
fi
