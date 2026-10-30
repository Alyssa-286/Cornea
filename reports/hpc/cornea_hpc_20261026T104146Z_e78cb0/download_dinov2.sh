#!/usr/bin/env bash
set -euo pipefail
REMOTE_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0"
PROJECT_ROOT="$REMOTE_ROOT/project_final"
PYTHON="$PROJECT_ROOT/.venv_visual/bin/python"
CHECKPOINT="$PROJECT_ROOT/checkpoints/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056"
export HF_HOME="$REMOTE_ROOT/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1
cd "$PROJECT_ROOT"
test ! -e "$CHECKPOINT"
"$PYTHON" - "$CHECKPOINT" "$REMOTE_ROOT" "$PROJECT_ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
checkpoint=Path(sys.argv[1])
remote_root=Path(sys.argv[2])
project=Path(sys.argv[3])
repo="facebook/dinov2-small"
revision="ed25f3a31f01632728cabb09d1542f84ab7b0056"
snapshot_download(repo_id=repo,revision=revision,local_dir=str(checkpoint),
                  allow_patterns=["config.json","preprocessor_config.json","model.safetensors","README.md"])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
files={p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(checkpoint.iterdir()) if p.is_file()}
metadata={"model_id":repo,"revision":revision,"license":"Apache-2.0 per model card",
          "model_card_url":f"https://huggingface.co/{repo}/tree/{revision}",
          "model_card_file":"README.md","weight_format":"safetensors",
          "files":files,"downloaded_at_revision":revision}
(checkpoint/"checkpoint_provenance.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
print(json.dumps(metadata,indent=2))
PY
"$PYTHON" - "$CHECKPOINT" "$REMOTE_ROOT" <<'PY'
import json, sys
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
checkpoint=Path(sys.argv[1])
remote=Path(sys.argv[2])
torch.set_num_threads(2)
processor=AutoImageProcessor.from_pretrained(checkpoint,local_files_only=True)
model=AutoModel.from_pretrained(checkpoint,local_files_only=True,use_safetensors=True).eval().to("cpu")
images=sorted((remote/"results"/"prebenchmark_smoke_cleanenv"/"images").glob("*.jpg"))
if not images: raise SystemExit("No smoke image available")
with Image.open(images[0]) as im:
    inputs=processor(images=im.convert("RGB"),return_tensors="pt")
with torch.inference_mode():
    output=model(**inputs)
embedding=output.last_hidden_state[:,0].numpy()
result={"status":"passed","device":"cpu","sample":images[0].name,"input_shape":list(inputs["pixel_values"].shape),
        "last_hidden_state_shape":list(output.last_hidden_state.shape),"cls_embedding_shape":list(embedding.shape),
        "finite":bool(__import__("numpy").isfinite(embedding).all()),"torch_cuda_available":torch.cuda.is_available()}
(remote/"logs"/"dinov2_cpu_smoke.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
PY

