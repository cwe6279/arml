# Fine-tuning a student model on ARML

Step 2 of the fine-tune. The teacher (Qwen3.8 Flash Next) wrote the examples in
`datagen/finetune/`. This trains a small student, Qwen3-8B by default, on them with QLoRA.
The goal is arm 3 in [bench/README.md](../bench/README.md): the same benchmark run on the tuned
model. The number to beat is Qwen3-8B with ARML and thinking off, 54 of 78.

## Setup (the NVIDIA machine, WSL)

```bash
git clone https://github.com/cwe6279/arml && cd arml
# copy datagen/finetune/train.jsonl and val.jsonl here, then check them:
cd datagen/finetune && sha256sum -c <(sed -n 's/^\([0-9a-f]\{64\}\)  /\1  /p' README.md) && cd ../..
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r finetune/requirements.txt
python finetune/train_qlora.py prepare        # expect 9344 train, 311 val, 0 dropped
```

## Run

```bash
python finetune/train_qlora.py check                       # the base model's score, for comparison
python finetune/train_qlora.py train                       # one GPU
python finetune/train_qlora.py check --adapter runs/qwen3-8b-arml/adapter
```

To use both GPUs, run one copy of the model on each card:
`torchrun --nproc_per_node 2 finetune/train_qlora.py train`. The effective batch stays 16. If it
hangs at the start under WSL, set `NCCL_P2P_DISABLE=1`, or fall back to one GPU.

`train` saves a checkpoint every 100 steps. `--resume runs/qwen3-8b-arml/checkpoint-N` resumes
from one. At the end, `runs/qwen3-8b-arml/adapter` holds the checkpoint with the lowest
validation loss.

## What it does

- **Data:** each example is rendered as llama.cpp renders the prompt at benchmark time: Qwen's
  chat template with thinking off, then the teacher's ARML turn and `<|im_end|>`. The loss
  counts only that turn. The examples are about 660 tokens long (median), and about 21 of them
  are the learned turn.
- **Training:** a 4-bit NF4 base, LoRA rank 16 (alpha 32) on every attention and MLP projection,
  2 epochs, learning rate 2e-4 with a cosine schedule, effective batch 16 (about 1,170 steps).
  Run `train --help` for the options.
- **`check`:** greedy decoding on 150 validation turns, graded with the repo's `arml` lint. It
  reports how many replies are clean ARML, how many start with the same block as the teacher,
  and how many tool turns have the same tool and the same exact arguments. It is a quick
  check, not the benchmark.

## Step 3: to a GGUF and the benchmark

```bash
python finetune/train_qlora.py merge --adapter runs/qwen3-8b-arml/adapter --out runs/qwen3-8b-arml/merged
python llama.cpp/convert_hf_to_gguf.py runs/qwen3-8b-arml/merged --outtype q8_0 \
    --outfile qwen3-8b-arml-Q8_0.gguf
```

Benchmark the GGUF on the same llama.cpp build and with the same flags as the base model's run
(`-ngl 999 -fa on -c 32768 --parallel 1 --jinja`). Run both thinking settings with
`--reasoning-fallback`, as in `bench/README.md`.
