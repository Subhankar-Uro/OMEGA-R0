# OMEGA-R0

A PyTorch Transformer training prototype and the implemented neural foundation of a broader cognitive intelligence research project. I implemented the decoder, optimizer and precision helpers, and checkpoint restoration for deterministic continuation.

## Why build the foundation?

Training results are difficult to evaluate when the model, precision, token budget and restart behavior are hidden. I implemented a decoder and the training pieces directly in PyTorch to make those decisions inspectable. R0-A is the verified neural foundation of a larger research direction; the released implementation is the decoder and training infrastructure.

| Explore | What is in this release |
| --- | --- |
| [Model architecture](MODEL.md) | Six decoder blocks, eight query heads and two KV heads, exact parameter accounting and grouped-attention diagram |
| [Training and checkpointing](TRAINING.md) | Batch/loss, precision, optimizer and token schedule, deterministic resume and evidence-gated roadmap |
| [Reproduction](#verify-on-cpu) | Hash-pinned CPU test path and the recorded local CUDA procedure |

## Three separate checks

| Check | Configuration | Measured result |
| --- | --- | --- |
| Default execution | 9,899,264 parameters, CPU and CUDA forward pass | Finite logits of shape 1 × 16 × 16,384 |
| Fixed-batch overfit | 31,904 parameters, one synthetic batch | Loss near 0.049767 at step 26 on both devices |
| Synthetic held-out evaluation | Separate small-model run, 80 updates, 154 train and 38 disjoint generated sequences | 56.14% held-out next-token accuracy on CPU and CUDA. Uniform chance was 3.125%. After two context tokens, accuracy was 58.83% against a 100% rule oracle. |

The held-out score applies to the generated task and the small training configuration. The default-model result establishes forward execution. The recorded local GPU suite passed 558 tests, including exact continuation after interrupting and restoring training state.

![Synthetic held-out task accuracy compared with uniform chance and a rule oracle](evidence/held-out-accuracy.png)

The figure uses the stored synthetic CPU result. It shows two model evaluation scopes. The rule oracle applies after two context tokens. Neither scope measures natural-language generalization.

## How it works

The decoder uses grouped-query attention, rotary positions, RMSNorm, SwiGLU and tied embeddings.

```mermaid
flowchart TD
  A[Fixed shifted token batch] --> B[Decoder-only Transformer]
  B --> C[Token cross-entropy]
  C --> D[Gradient clipping and AdamW]
  D --> E[Updated parameters and optimizer state]
  E --> B
  E --> F[Checkpoint and resume]
```

## Verify on CPU

Use Python 3.11.15 on Linux x86-64. The same hash-pinned requirements file is used by the GitHub Actions CPU job. CUDA-specific tests skip on this runner.

~~~bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-ci.txt
PYTHONPATH=src python -m pytest -q
~~~

## Reproduce the local CUDA qualification

The measured environment used Ubuntu under WSL, Python 3.11.15, PyTorch 2.14.1+cu130, native sm_120, and driver 596.13. The script generates its own data.

~~~bash
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-tested-cu130.txt
source .venv/bin/activate
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/phase2_omega_check.py --device cpu --output evidence/local-cpu.json
PYTHONPATH=src python scripts/phase2_omega_check.py --device cuda --output evidence/local-cuda.json
~~~

Read the [CPU evaluation](evidence/phase2-cpu.json) and [CUDA evaluation](evidence/phase2-cuda.json) for the exact results and configuration.

[Training data flow, evidence boundaries and future tests](ARCHITECTURE.md).

## Attribution and usage

Original materials by Soumya Subhankar Ranasingh are provided for portfolio inspection and technical discussion. Existing third-party terms apply to their respective materials. See the [copyright and usage notice](COPYRIGHT.md) for permissions and contact details.
