# Run OSFP4 with LLM Compressor, compressed-tensors, and vLLM

Calibrate Llama 3.1 8B Instruct, export an NVFP4 checkpoint, and serve it on one NVIDIA Blackwell GPU. Each submodule pins the commit on its fork’s `osfp4-diagonal-transform` branch used for the first published accuracy table in [LLM Compressor RFC #3412, design note](https://github.com/vllm-project/llm-compressor/issues/3412#issuecomment-6629774361).

| Fork | Branch | Pinned commit | Role |
| --- | --- | --- | --- |
| orimeirgit/llm-compressor-for-osfp4 | [`osfp4-diagonal-transform`](https://github.com/orimeirgit/llm-compressor-for-osfp4/tree/osfp4-diagonal-transform) | [39c2bd5a](https://github.com/orimeirgit/llm-compressor-for-osfp4/tree/39c2bd5a073fc6eb4a0c8f846e05ed5fb92f8eb0) | Runs the OSFP4 modifier and optimizes smoothing and block scales. |
| orimeirgit/compressed-tensors-for-osfp4 | [`osfp4-diagonal-transform`](https://github.com/orimeirgit/compressed-tensors-for-osfp4/tree/osfp4-diagonal-transform) | [30d017ee](https://github.com/orimeirgit/compressed-tensors-for-osfp4/tree/30d017eec16e3d365be66017cbc1a57782ff7bcb) | Serializes explicit input scales as diagonal transforms. |
| neriahbd/vllm-for-osfp4 | [`osfp4-diagonal-transform`](https://github.com/neriahbd/vllm-for-osfp4/tree/osfp4-diagonal-transform) | [276a5918](https://github.com/neriahbd/vllm-for-osfp4/tree/276a59186a530a0fae0aeae8d84018b48ae79a2b) | Loads those scales and applies them during inference. |

## 1. Prepare the GPU host

Use Linux x86-64 with one NVFP4-capable Blackwell GPU, a CUDA 13.0 development toolkit with `nvcc`, a compatible NVIDIA driver, a C/C++ build toolchain, Rust via rustup, Python 3.12, Git, and uv. Allow space for the vLLM build, BF16 source weights, Hugging Face cache, and exported checkpoint. The reference machine had a 96 GB RTX PRO 6000 Blackwell Server Edition. For the full W4A4 SIC run at these pins, the authors measured 40.2 GiB peak GPU process memory and 56.7 GiB peak host RSS during calibration. The smaller command below still loads the 8B model. [Reference measurements](https://github.com/vllm-project/llm-compressor/issues/3412#issuecomment-6629774361)

Use a GitHub account with read access to this private repository and a Hugging Face account with approved access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).

```bash
git clone --recurse-submodules https://github.com/neriahbd/OSFP4-RFC.git
cd OSFP4-RFC
git submodule status
nvidia-smi
nvcc --version
```

For an existing clone, run `git submodule update --init --recursive`. The three commit prefixes should match the table.

## 2. Install the forks

Run these commands from the repository root in Bash. The compressed-tensors dependency constraints differ between LLMC and vLLM at these revisions. The uv override resolves both to the same local fork. vLLM builds its native extensions against the CUDA-enabled PyTorch in the virtual environment.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export UV_TORCH_BACKEND=cu130
export MAX_JOBS=4
uv pip install -r forks/vllm/requirements/build/cuda.txt

python - <<'PY'
from pathlib import Path
fork = Path("forks/compressed-tensors").resolve().as_uri()
Path(".venv/osfp4-overrides.txt").write_text(f"compressed-tensors @ {fork}\n")
PY

BUILD_TYPE=dev uv pip install --no-build-isolation-package vllm \
  --overrides .venv/osfp4-overrides.txt \
  "transformers==5.22.1" ./forks/llm-compressor ./forks/vllm

hf auth login
```

Skip the login command if the host already has an authorized Hugging Face token. Check the three fork-specific imports before downloading the model.

```bash
python - <<'PY'
import torch
from compressed_tensors.transform import TransformFactory
from llmcompressor.modifiers.osfp4 import OSFP4Modifier
from vllm.model_executor.layers.quantization.compressed_tensors.transform.module import DiagonalTransform

assert torch.cuda.is_available(), "CUDA is unavailable in this environment"
assert "diagonal" in TransformFactory.registered_names(), "Check the compressed-tensors override"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(OSFP4Modifier.__name__, DiagonalTransform.__name__)
PY
```

## 3. Calibrate and export

Start with a small RTN run to exercise the full export and reload path. The script streams FineWeb-Edu, keeps documents long enough for the selected sequence length, and takes one window per document. Each window starts with a BOS token. The checkpoint and tokenizer are written together to a fresh output directory.

```bash
export CHECKPOINT="$PWD/runs/llama31-smoke"
python calibrate.py --mode rtn --samples 8 --length 128 --steps 1 --output "$CHECKPOINT"
```

For the RFC's W4A4 SIC calibration, use the command below. It selects 1,024 documents × 2,048 tokens at FineWeb-Edu revision `87f09149`, in stream order. The recipe uses BF16 weights, 80 optimization steps, learning rate 0.12, damping 0.01, automatic activation subsampling, sequential error propagation, and CPU activation offload. The modifier targets all linear layers except `lm_head`. Choose `--scheme NVFP4A16` for W4A16 or `--mode rtn` for OSFP4 RTN. Both OSFP4 modes use calibration data.

```bash
export CHECKPOINT="$PWD/runs/llama31-nvfp4-sic"
python calibrate.py --scheme NVFP4 --mode sic --output "$CHECKPOINT"
```

Either command sets `CHECKPOINT` for the remaining steps. Use one process and the single OSFP4 modifier for this dense Llama recipe.

## 4. Check the exported scales

Folded scales are already in the model parameters. For each layer that still needs input smoothing, compressed-tensors saves a BF16 vector. The checkpoint weights already include the inverse scaling. This check reads safetensors headers across all shards and verifies that every declared runtime target has a vector.

```bash
python - "$CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path
from safetensors import safe_open

root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())["quantization_config"]
assert config["quant_method"] == "compressed-tensors"
group = config["transform_config"]["config_groups"]["smooth_quant"]
assert group["type"] == "diagonal"
expected = set()
suffix = ".smooth_quant_input.weight"
for rule in group["apply"]:
    assert rule["location"] == "input" and not rule.get("inverse", False)
    expected.update(name + suffix for name in rule["targets"])
actual = set()
packed = False
for path in root.glob("*.safetensors"):
    with safe_open(path, framework="pt", device="cpu") as shard:
        for key in shard.keys():
            packed |= key.endswith(".weight_packed")
            if key.endswith(suffix):
                vector = shard.get_slice(key)
                assert vector.get_dtype() == "BF16" and len(vector.get_shape()) == 1, key
                actual.add(key)
assert packed and expected and actual == expected, (packed, expected ^ actual)
print(f"Verified packed weights and {len(actual)} diagonal input vectors")
PY
```

## 5. Serve and send a request

Start the forked vLLM server from the same environment. It detects the compressed-tensors format from the exported config and applies diagonal scales before the linear operation. This example uses tensor parallel size one and eager execution. For the documented W4A4 runs, select the CUTLASS backend.

```bash
vllm serve "$CHECKPOINT" --served-model-name osfp4-llama \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --tensor-parallel-size 1 --enforce-eager --max-model-len 2048 \
  --linear-backend cutlass
```

For a weight-only `NVFP4A16` export, omit `--linear-backend cutlass` to allow the fork to select its weight-only kernel. Once the server reports that startup is complete, send this request from another terminal on the GPU host.

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"osfp4-llama","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32}'
```

A successful reload returns HTTP 200 with generated text in `choices[0].message.content`. The short RTN run checks the pipeline. Use the full calibration settings for quality comparisons. The RFC gives the lm-eval tasks, prompting conventions, and WikiText-2 windowing used for the original measurements. The subsequent memory update reports results from a later optimizer revision. [Evaluation protocol](https://github.com/vllm-project/llm-compressor/issues/3412#issuecomment-6629774361) · [Later memory update](https://github.com/vllm-project/llm-compressor/issues/3412#issuecomment-6670156404)
