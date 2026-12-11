#!/bin/bash
# Download the G1-retargeted LAFAN1 motions and the G1 description, then build the MJCF asset; set up RP1 from
# RoboParty's rp1_description (meshes) and assets/rp1_28dof_mjlab (capsule-collision MJCF).
# LAFAN1 (Ubisoft La Forge) is CC BY-NC-ND 4.0; the Unitree G1 description is BSD-3-Clause.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
API=https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main
list() { curl -s "$API/$1" | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]"; }
mkdir -p data/lafan1_g1 data/g1_description/meshes
for f in $(list g1); do curl -sfL -o "data/lafan1_g1/$(basename "$f")" "$HF/resolve/main/$f"; done
curl -sfL -o data/g1_description/g1_29dof_rev_1_0.urdf "$HF/resolve/main/robot_description/g1/g1_29dof_rev_1_0.urdf"
for f in $(list robot_description/g1/meshes); do curl -sfL -o "data/g1_description/meshes/$(basename "$f")" "$HF/resolve/main/$f"; done
echo "motions: $(ls data/lafan1_g1 | wc -l) clips"
uv run python tools/urdf_to_mjcf.py

RP1=19081d6f9fd5b613a304a7749f5886b30eb7a022  # github.com/Roboparty/rp1_description
mkdir -p data/rp1_28dof_mjlab/meshes
curl -sfL "https://codeload.github.com/Roboparty/rp1_description/tar.gz/$RP1" |
  tar -xz -C data/rp1_28dof_mjlab/meshes --strip-components=2 "rp1_description-$RP1/meshes"
cp assets/rp1_28dof_mjlab/rp1_28dof.xml data/rp1_28dof_mjlab/
echo "RP1: $(ls data/rp1_28dof_mjlab/meshes | wc -l) meshes"

UM=1a37b051a10be723405b7ed6dc839361af036d88  # github.com/unitreerobotics/unitree_mujoco: G1 of tools/diversity
mkdir -p data/unitree_mujoco_g1
curl -sfL "https://codeload.github.com/unitreerobotics/unitree_mujoco/tar.gz/$UM" |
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
