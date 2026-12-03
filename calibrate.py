"""Calibrate the dense Llama model used in LLM Compressor RFC 3412."""

import argparse
from pathlib import Path


MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DATA = "HuggingFaceFW/fineweb-edu"
DATA_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scheme", choices=["NVFP4", "NVFP4A16"], default="NVFP4")
    parser.add_argument("--mode", choices=["sic", "rtn"], default="sic")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    if min(args.samples, args.length, args.steps) < 1:
        parser.error("--samples, --length and --steps must be positive")
    if args.output.exists():
        parser.error(f"choose a fresh output directory: {args.output}")

    import torch
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.osfp4 import OSFP4Modifier
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        parser.error("CUDA is required for this run")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    stream = load_dataset(
        DATA, "sample-10BT", split="train", revision=DATA_REVISION, streaming=True
    )
    samples = []
    for document in stream:
        # Reserve the first position for one BOS, just as in the RFC corpus.
        ids = tokenizer(document["text"], add_special_tokens=False)["input_ids"]
        if len(ids) + 1 >= args.length:
            tokens = [tokenizer.bos_token_id, *ids[: args.length - 1]]
            samples.append({"input_ids": torch.tensor(tokens, dtype=torch.long)})
        if len(samples) == args.samples:
            break
    if len(samples) != args.samples:
        raise RuntimeError(f"only found {len(samples)} documents of sufficient length")
    print(f"Calibrating on {len(samples) * args.length:,} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=DataLoader(samples, batch_size=1, shuffle=False),
        recipe=OSFP4Modifier(
            targets=["Linear"],
            ignore=["lm_head"],
            scheme=args.scheme,
            optimization_mode=args.mode,
            steps=args.steps,
            lr=0.12,
            dampening_frac=0.01,
            activation_subsample_size="auto",
        ),
        pipeline="sequential",
        propagate_error=True,
        sequential_offload_device="cpu",
        num_calibration_samples=args.samples,
        max_seq_length=args.length,
    )
    model.save_pretrained(args.output, save_compressed=True)
    tokenizer.save_pretrained(args.output)
    print(f"Checkpoint saved to {args.output}")


if __name__ == "__main__":
    main()
