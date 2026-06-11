#!/usr/bin/env bash
set -euo pipefail

# -------------------- defaults --------------------
CKPT_DIR=""
HF_DIR=""
REPO_ID=""
PRIVATE=0
KEEP_BIN=0
SHARD_SIZE="2GB"
TOKEN=""                # optional; pass your HF token to avoid prompts
COMMIT_MSG="Initial 8B checkpoint (sharded safetensors)"

# -------------------- args ------------------------
usage() {
  cat <<EOF
Usage:
  $0 --ckpt <out/.../final> --repo <user/repo> [--hf-dir <path>] [--private]
     [--keep-bin] [--shard-size 2GB] [--token <HF_TOKEN>] [--msg "<commit>"]

Examples:
  $0 --ckpt out/model_LR1e5/final --repo aleynabeste/ZeoDapModelLR1e5
  $0 -c out/run42/final -r aleynabeste/MyNewModel --private --token HF_xxx
  $0 -c out/runX/final -r aleynabeste/ZeoDapModel7 --keep-bin --shard-size 3GB
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--ckpt) CKPT_DIR="$2"; shift 2;;
    --hf-dir)  HF_DIR="$2"; shift 2;;
    -r|--repo) REPO_ID="$2"; shift 2;;
    --private) PRIVATE=1; shift;;
    --keep-bin) KEEP_BIN=1; shift;;
    --shard-size) SHARD_SIZE="$2"; shift 2;;
    --token) TOKEN="$2"; shift 2;;
    --msg) COMMIT_MSG="$2"; shift 2;;
    -h|--help) usage;;
    *) echo "Unknown arg: $1"; usage;;
  esac
done

[[ -z "${CKPT_DIR}" || -z "${REPO_ID}" ]] && usage
HF_DIR="${HF_DIR:-$(dirname "$CKPT_DIR")/hf}"

# -------------------- checks ----------------------
command -v litgpt >/dev/null || { echo "litgpt not in PATH"; exit 1; }
command -v git >/dev/null || { echo "git not in PATH"; exit 1; }
command -v git-lfs >/dev/null || { echo "git-lfs not in PATH"; exit 1; }
python - <<'PY' >/dev/null 2>&1 || { echo "Python not available"; exit 1; }
import torch, transformers  # just ensure these import
PY

echo ">> CKPT_DIR = $CKPT_DIR"
echo ">> HF_DIR   = $HF_DIR"
echo ">> REPO_ID  = $REPO_ID"

# -------------------- 1) convert -------------------
rm -rf "$HF_DIR"
mkdir -p "$HF_DIR"
litgpt convert_from_litgpt "$CKPT_DIR" "$HF_DIR"

# rename weights if present
if [[ -f "$HF_DIR/model.pth" ]]; then
  mv "$HF_DIR/model.pth" "$HF_DIR/pytorch_model.bin"
fi

# bring over JSON helpers (quiet if some missing)
cp "$CKPT_DIR"/{config.json,tokenizer*.json,generation_config.json} "$HF_DIR"/ 2>/dev/null || true

# sanity: require a config.json
[[ -f "$HF_DIR/config.json" ]] || { echo "Missing config.json in $HF_DIR"; exit 1; }

# -------------------- 2) shard --------------------
python - <<PY
from transformers import AutoModelForCausalLM
m = r"$HF_DIR"
print("Sharding from:", m)
model = AutoModelForCausalLM.from_pretrained(m, torch_dtype="auto")
model.save_pretrained(m, safe_serialization=True, max_shard_size=r"$SHARD_SIZE")
print("✅ wrote sharded safetensors")
PY

# optional: drop the big .bin
if [[ $KEEP_BIN -eq 0 && -f "$HF_DIR/pytorch_model.bin" ]]; then
  rm "$HF_DIR/pytorch_model.bin"
fi

# -------------------- 3) init git+LFS --------------
cd "$HF_DIR"

# Configure user if missing (use env if provided)
git config user.name >/dev/null 2>&1 || git config user.name "${GIT_USER_NAME:-autopush}"
git config user.email >/dev/null 2>&1 || git config user.email "${GIT_USER_EMAIL:-autopush@example.com}"

git init
git lfs install
git lfs track "*.safetensors"
# ensure .gitattributes is committed
echo "*.safetensors filter=lfs diff=lfs merge=lfs -text" >> .gitattributes

git add .
git commit -m "$COMMIT_MSG"
git branch -M main

# -------------------- 4) create repo ---------------
if command -v huggingface-cli >/dev/null; then
  if [[ $PRIVATE -eq 1 ]]; then
    huggingface-cli repo create "$REPO_ID" --type model --private --yes || true
  else
    huggingface-cli repo create "$REPO_ID" --type model --yes || true
  fi
fi

# set remote (with token if provided to avoid GUI prompts)
if git remote get-url origin >/dev/null 2>&1; then
  git remote remove origin
fi

if [[ -n "$TOKEN" ]]; then
  git remote add origin "https://$TOKEN@huggingface.co/$REPO_ID"
else
  git remote add origin "https://huggingface.co/$REPO_ID"
fi

# -------------------- 5) push ----------------------
# overwrite auto README commit on first push
git push -u origin main --force-with-lease

echo "🎉 Done → https://huggingface.co/$REPO_ID"
