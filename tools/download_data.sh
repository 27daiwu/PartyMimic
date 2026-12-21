#!/usr/bin/env bash
# PartyMimic offline data setup.
#
# Default (no group): ONLY the resources the default G1 video pipeline needs, in this order
#   1. checkpoints/g1_mlp.pt                  training warm start
#   2. data/g1_description/ (URDF + meshes)   G1 model
#   3. data/g1_description/g1_29dof.xml       MJCF built from the URDF
# LAFAN1, RP1, RP1H and the diversity-analysis G1 model are opt-in groups (see --help).
# Sim2Sim uses the tracked assets/g1/g1_mode_13_15.xml and packaging uses the tracked
# deploy/partymimic_cpp template, so neither needs another download.
#
# Every direct download has a pinned commit and SHA-256, resumes via .part files,
# reports curl progress and speed, and retries timeout/stall/network failures. Re-running is safe.
# Third-party terms: LAFAN1 (Ubisoft La Forge) is CC BY-NC-ND 4.0; the Unitree G1 description is
# BSD-3-Clause; RP1/RP1H follow Roboparty/rp1_description and the upstream PartyMimic notices.
set -euo pipefail
cd "$(dirname "$0")/.."

HF_DATASET="lvhaidong/LAFAN1_Retargeting_Dataset"
HF_REVISION="ce1572906efe6157840e8474d5a0d7aa87481e74"
HF_ENDPOINT="${HF_ENDPOINT:-${HF_MIRROR:-https://huggingface.co}}"
HF_ENDPOINT="${HF_ENDPOINT%/}"
HF_BASE="${HF_ENDPOINT}/datasets/${HF_DATASET}/resolve/${HF_REVISION}"
RAW="https://raw.githubusercontent.com"

UPSTREAM_CKPT_REV="ac099bf832ac4018fda3bcf0067480797e223c53"  # github.com/Roboparty/PartyMimic: pretrained G1 / RP1 policies
UPSTREAM_RP1H_REV="b8836053acb2f096477b896dd5231e498f073aa9"  # github.com/Roboparty/PartyMimic: RP1 + DH116S files
RP1_DESC_REV="19081d6f9fd5b613a304a7749f5886b30eb7a022"         # github.com/Roboparty/rp1_description
UNITREE_REV="1a37b051a10be723405b7ed6dc839361af036d88"          # github.com/unitreerobotics/unitree_mujoco

MANIFEST_DIR="tools/download_manifests"
G1_URDF="data/g1_description/g1_29dof_rev_1_0.urdf"
G1_MJCF="data/g1_description/g1_29dof.xml"
RP1_XML_SRC="assets/rp1_28dof_mjlab/rp1_28dof.xml"
RP1_XML_DST="data/rp1_28dof_mjlab/rp1_28dof.xml"

RETRIES="${PM_DOWNLOAD_RETRIES:-5}"
RETRY_DELAY="${PM_DOWNLOAD_RETRY_DELAY:-3}"
CONNECT_TIMEOUT="${PM_DOWNLOAD_CONNECT_TIMEOUT:-20}"
MAX_TIME="${PM_DOWNLOAD_TIMEOUT:-1800}"
STALL_TIME="${PM_DOWNLOAD_STALL_TIMEOUT:-60}"
STALL_SPEED="${PM_DOWNLOAD_STALL_SPEED:-1024}"
SLEEP="sleep"

usage() {
  cat <<'EOF'
Usage: tools/download_data.sh [GROUP ...]
       tools/download_data.sh --g1 | --lafan1 | --rp1 | --rp1h | --diversity | --all

Groups (default: g1):
  g1         G1 video-pipeline essentials only: checkpoints/g1_mlp.pt first, then the G1
             URDF/meshes and the generated data/g1_description/g1_29dof.xml.
  lafan1     The 40 G1-retargeted LAFAN1 clips (data/lafan1_g1). Needed for the full-library /
             generalist recipe and LAFAN1 demos, NOT for the custom-video G1 pipeline.
  rp1        RP1 description meshes + MJCF and checkpoints/rp1_mlp.pt.
  rp1h       RP1 + DH116S hand meshes and policy (checkpoints/rp1_dh116s.pt/.onnx).
  diversity  G1 MJCF + referenced meshes for tools/diversity, under data/unitree_mujoco_g1.
  all, full  Every group above (the complete download).

Environment:
  HF_ENDPOINT   Hugging Face base URL, e.g. https://hf-mirror.com (HF_MIRROR is also accepted).
  HTTPS_PROXY / HTTP_PROXY / ALL_PROXY / NO_PROXY   inherited by curl and uv.
  PM_DOWNLOAD_RETRIES=5          attempts per file
  PM_DOWNLOAD_RETRY_DELAY=3      seconds between attempts
  PM_DOWNLOAD_CONNECT_TIMEOUT=20 connect timeout in seconds
  PM_DOWNLOAD_TIMEOUT=1800       max seconds per attempt
  PM_DOWNLOAD_STALL_TIMEOUT=60   abort an attempt after this many seconds below 1 KiB/s
  PM_RP1H=1                      include rp1h when no group is given (old opt-in switch)

The script pins sources by commit, verifies every downloaded file against a pinned SHA-256,
resumes *.part files, retries timeout/network failures, and skips files that already verify.
EOF
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

check_sha() {
  local file="$1" want="$2" got
  [[ -f "$file" ]] || return 1
  got="$(sha256sum -- "$file" | awk '{print $1}')"
  [[ "$got" == "$want" ]]
}

quarantine() {
  local dst="$1" bad="$1.bad"
  printf '    existing file failed sha256; moved to %s\n' "$bad"
  mv -f -- "$dst" "$bad"
}

# download_file <url> <destination> <sha256> <label>
download_file() {
  local url="$1" dst="$2" want="$3" label="$4"
  local part="${dst}.part" attempt rc
  local -a cargs

  printf '  %s\n' "$label"
  if [[ -f "$dst" ]]; then
    if check_sha "$dst" "$want"; then
      rm -f -- "$part"
      printf '    already complete (sha256 OK)\n'
      return 0
    fi
    quarantine "$dst"
  fi
  [[ ! -d "$dst" ]] || die "destination is a directory: $dst"
  mkdir -p "$(dirname "$dst")"

  for ((attempt = 1; attempt <= RETRIES; attempt++)); do
    cargs=(--fail --location
      --connect-timeout "$CONNECT_TIMEOUT" --max-time "$MAX_TIME"
      --speed-limit "$STALL_SPEED" --speed-time "$STALL_TIME")
    if [[ -s "$part" ]]; then
      printf '    attempt %d/%d: resuming %s\n' "$attempt" "$RETRIES" "$part"
      cargs+=(-C -)
    else
      printf '    attempt %d/%d\n' "$attempt" "$RETRIES"
    fi

    if curl "${cargs[@]}" --output "$part" -- "$url"; then
      if check_sha "$part" "$want"; then
        mv -f -- "$part" "$dst"
        printf '    verified sha256\n'
        return 0
      fi
      printf '    integrity check FAILED; discarding the partial file and retrying\n'
      rm -f -- "$part"
    else
      rc=$?
      if ((rc == 33)) && [[ -s "$part" ]]; then
        printf '    server refused range resume; discarding the partial file and retrying\n'
        rm -f -- "$part"
      else
        if [[ -s "$part" ]]; then
          printf '    download failed (curl exit %d); partial file kept for resume\n' "$rc"
        else
          printf '    download failed (curl exit %d)\n' "$rc"
        fi
      fi
    fi

    if ((attempt < RETRIES)); then
      printf '    retrying in %ss\n' "$RETRY_DELAY"
      "$SLEEP" "$RETRY_DELAY"
    fi
  done

  die "download failed after ${RETRIES} attempts: $dst
  URL: $url
  Retry the same command (completed files are skipped; partial files resume): ${RETRY_CMD}
  If Hugging Face is slow: HF_ENDPOINT=https://hf-mirror.com ${RETRY_CMD}
  Behind a proxy: export HTTPS_PROXY=http://HOST:PORT (curl and uv inherit the proxy variables)."
}

# download_manifest <manifest> <url-base> <remote-prefix> <local-prefix>
download_manifest() {
  local manifest="$1" url_base="$2" remote_prefix="$3" local_prefix="$4"
  local total line i=0 want path rel remote

  [[ -f "$manifest" ]] || die "missing manifest: $manifest"
  total="$(awk '!/^[[:space:]]*#/ && NF >= 2 {n++} END {print n + 0}' "$manifest")"
  ((total > 0)) || die "empty manifest: $manifest"
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    read -r want path <<<"$line"
    i=$((i + 1))
    if [[ -n "$local_prefix" ]]; then
      rel="${path#"$local_prefix"}"
      [[ "$rel" != "$path" ]] || die "manifest path outside $local_prefix: $path"
    else
      rel="$path"
    fi
    remote="${remote_prefix}${rel}"
    download_file "${url_base}${remote}" "$path" "$want" "[$i/$total] $path"
  done < <(awk '!/^[[:space:]]*#/ && NF >= 2 {print $1, $2}' "$manifest")
  printf '  verified %d/%d files from %s\n' "$i" "$total" "$manifest"
}

# build_g1_mjcf: regenerate only when the MJCF is missing or older than its URDF.
build_g1_mjcf() {
  if [[ -s "$G1_MJCF" && "$G1_MJCF" -nt "$G1_URDF" ]]; then
    printf '  %s is present and newer than the URDF; skipping rebuild\n' "$G1_MJCF"
    return 0
  fi
  printf '  building %s from %s\n' "$G1_MJCF" "$G1_URDF"
  if [[ -x .venv/bin/python ]]; then
    .venv/bin/python tools/urdf_to_mjcf.py
  elif command -v uv >/dev/null 2>&1; then
    uv run python tools/urdf_to_mjcf.py
  else
    die "cannot build the G1 MJCF: neither .venv/bin/python nor uv is available; run \`uv sync\` first"
  fi
  [[ -s "$G1_MJCF" ]] || die "MJCF build did not produce $G1_MJCF"
}

stage_g1() {
  stage "G1 warm-start checkpoint"
  download_file "${RAW}/Roboparty/PartyMimic/${UPSTREAM_CKPT_REV}/checkpoints/g1_mlp.pt" "checkpoints/g1_mlp.pt" \
    "0ea7ee91901c123a9768e17783e09e6c18c9c5193ed26a687db1ba01e2123f4b" "checkpoints/g1_mlp.pt"
  stage "G1 description (URDF + meshes)"
  download_manifest "${MANIFEST_DIR}/g1_description.sha256" "${HF_BASE}/" "robot_description/g1/" "data/g1_description/"
  stage "G1 MJCF"
  build_g1_mjcf
}

stage_lafan1() {
  stage "LAFAN1 G1 clips (optional)"
  download_manifest "${MANIFEST_DIR}/lafan1_g1.sha256" "${HF_BASE}/" "g1/" "data/lafan1_g1/"
}

stage_rp1() {
  stage "RP1 pretrained checkpoint"
  download_file "${RAW}/Roboparty/PartyMimic/${UPSTREAM_CKPT_REV}/checkpoints/rp1_mlp.pt" "checkpoints/rp1_mlp.pt" \
    "a60dc78d3b09a38e64c07b85abac004a771867d270a0494629601c15f182afef" "checkpoints/rp1_mlp.pt"
  stage "RP1 description meshes"
  download_manifest "${MANIFEST_DIR}/rp1_28dof_meshes.sha256" "${RAW}/Roboparty/rp1_description/${RP1_DESC_REV}/" "" "data/rp1_28dof_mjlab/"
  stage "RP1 MJCF"
  mkdir -p "$(dirname "$RP1_XML_DST")"
  if [[ -f "$RP1_XML_DST" ]] && cmp -s "$RP1_XML_SRC" "$RP1_XML_DST"; then
    printf '  %s is present and matches assets/; skipping copy\n' "$RP1_XML_DST"
  else
    cp -- "$RP1_XML_SRC" "$RP1_XML_DST"
    printf '  copied %s -> %s\n' "$RP1_XML_SRC" "$RP1_XML_DST"
  fi
}

stage_rp1h() {
  stage "RP1 + DH116S meshes and policy"
  download_manifest "assets/rp1_dh116s/SHA256SUMS" "${RAW}/Roboparty/PartyMimic/${UPSTREAM_RP1H_REV}/" "" ""
}

stage_diversity() {
  stage "G1 model for tools/diversity"
  download_manifest "${MANIFEST_DIR}/unitree_mujoco_g1.sha256" \
    "${RAW}/unitreerobotics/unitree_mujoco/${UNITREE_REV}/unitree_robots/g1/" "" "data/unitree_mujoco_g1/"
}

declare -A GROUP_STAGES=([g1]=3 [lafan1]=1 [rp1]=3 [rp1h]=1 [diversity]=1)
SELECTED=()
add_group() {
  local g
  for g in "${SELECTED[@]}"; do [[ "$g" == "$1" ]] && return 0; done
  SELECTED+=("$1")
}

EXPLICIT=0
while (($#)); do
  case "$1" in
    g1|lafan1|rp1|rp1h|diversity) EXPLICIT=1; add_group "$1" ;;
    all|full) EXPLICIT=1; for g in g1 lafan1 rp1 rp1h diversity; do add_group "$g"; done ;;
    --g1|--lafan1|--rp1|--rp1h|--diversity) EXPLICIT=1; add_group "${1#--}" ;;
    --all|--full) EXPLICIT=1; for g in g1 lafan1 rp1 rp1h diversity; do add_group "$g"; done ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'ERROR: unknown group/option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
if ((EXPLICIT == 0)); then
  add_group g1
  [[ "${PM_RP1H:-0}" == "1" ]] && add_group rp1h
fi

command -v curl >/dev/null 2>&1 || die "curl is required (install curl and re-run)"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required (install coreutils and re-run)"
[[ "$RETRIES" =~ ^[1-9][0-9]*$ ]] || die "PM_DOWNLOAD_RETRIES must be a positive integer"
[[ "$RETRY_DELAY" =~ ^[0-9]+$ ]] || die "PM_DOWNLOAD_RETRY_DELAY must be a non-negative integer"
[[ "$CONNECT_TIMEOUT" =~ ^[0-9]+$ ]] || die "PM_DOWNLOAD_CONNECT_TIMEOUT must be a non-negative integer"
[[ "$MAX_TIME" =~ ^[0-9]+$ ]] || die "PM_DOWNLOAD_TIMEOUT must be a non-negative integer"
[[ "$STALL_TIME" =~ ^[0-9]+$ ]] || die "PM_DOWNLOAD_STALL_TIMEOUT must be a non-negative integer"
[[ "$STALL_SPEED" =~ ^[0-9]+$ ]] || die "PM_DOWNLOAD_STALL_SPEED must be a non-negative integer"

RETRY_CMD="tools/download_data.sh ${SELECTED[*]}"
STAGE_TOTAL=0
for g in "${SELECTED[@]}"; do STAGE_TOTAL=$((STAGE_TOTAL + GROUP_STAGES[$g])); done
STAGE=0
stage() {
  STAGE=$((STAGE + 1))
  printf '\n[%d/%d] %s\n' "$STAGE" "$STAGE_TOTAL" "$*"
}

on_interrupt() {
  printf '\nInterrupted. Partial downloads are kept in *.part; rerun the same command to resume.\n' >&2
  exit 130
}
trap on_interrupt INT TERM

printf 'PartyMimic data download: groups=%s, HF endpoint=%s\n' "${SELECTED[*]}" "$HF_ENDPOINT"
printf 'Retry: %s; verify SHA-256 and skip completed files; resume partial downloads\n' "$RETRY_CMD"

for g in "${SELECTED[@]}"; do "stage_${g}"; done

if ((STAGE_TOTAL == 1)); then
  printf '\nDone (1 stage).\n'
else
  printf '\nDone (%d stages).\n' "$STAGE_TOTAL"
fi
for g in "${SELECTED[@]}"; do
  if [[ "$g" == g1 ]]; then
    printf 'G1 video-pipeline resources are ready. Next: ./pm doctor && ./partymimic.sh run <dance>\n'
    break
  fi
done
printf 'Optional groups: lafan1 | rp1 | rp1h | diversity | all (see --help)\n'
