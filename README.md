# OMEGA-R0

A decoder-only Transformer training prototype with a bounded synthetic validation experiment.

I implemented the decoder, fixed-batch training check, optimizer scheduling, mixed-precision helpers and checkpoint state. The model uses grouped-query attention, rotary position embeddings, RMSNorm, SwiGLU and tied embeddings.

```mermaid
flowchart LR
  A[Fixed shifted token batch] --> B[Decoder-only Transformer]
  B --> C[Token cross-entropy]
  C --> D[Gradient clipping and AdamW]
  D --> E[Updated parameters and optimizer state]
  E --> B
  E --> F[Checkpoint and resume]
```

## Reproduce the bounded experiment

The native source revision is b32de31915eefcea12a01363df234b11c7f1df1f.

Validation used WSL Ubuntu, Python 3.11.15, PyTorch 2.14.1+cu130 and setuptools 84.2.1. The CUDA build loaded native sm_120 kernels on an RTX 5050 Laptop GPU with driver 596.13. CPU execution uses the same wheel. The Linux x86-64 lock records the project dependencies. Reproduce the audited shared test environment with:

~~~bash
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-tested-cu130.txt
source .venv/bin/activate
~~~


From the source root with the project dependencies available:

```bash
PYTHONPATH=src python -m pytest
PYTHONPATH=src python -m omega.experiments.tiny_overfit
```

The example selects CUDA when present and can run on CPU with `CUDA_VISIBLE_DEVICES=""`. It uses a fixed synthetic batch, FP32, a 100-step cap and a documented stopping rule. The separately measured CUDA and CPU runs both reached a final loss near 0.049767 at step 26. The CUDA run started at 3.486089 loss. The tiny model has 31,904 parameters. The default architecture contains 9,899,264 parameters and was instantiated for counting. Training evidence applies to the tiny configuration. The fixed-batch loss and accuracy establish an end-to-end training check within its narrow setup.

| Path | Purpose |
| --- | --- |
| `src/omega/model/` | Decoder, attention and normalization |
| `src/omega/training/` | Batch, objective, schedule, precision and checkpoint utilities |
| `src/omega/experiments/tiny_overfit.py` | Bounded deterministic training demonstration |
| `tests/` | Unit and integration coverage |

This prototype does not report language generalization or training scale. Mini-Inference Engine is a separate cache-parity project.

## Qualified runtime evaluation

~~~bash
PYTHONPATH=src python scripts/phase2_omega_check.py --device cpu --output evidence/local-cpu.json
PYTHONPATH=src python scripts/phase2_omega_check.py --device cuda --output evidence/local-cuda.json
~~~

All 558 tests passed on the qualified runtime, including checkpoint serialization and exact interrupted/resumed trajectory checks. The default model passed finite forward checks on CPU and CUDA with 9,899,264 parameters and logits shaped 1 × 16 × 16,384.

The fixed-batch 31,904-parameter check again reached final loss near 0.049767 in 26 steps on both devices. A separate 80-update experiment used 154 procedurally generated training sequences and 38 disjoint held-out sequences. The model achieved 56.14% held-out next-token accuracy on both CPU and CUDA. Uniform chance is 3.125%. Accuracy after two context tokens was 58.83%, below the 100% rule oracle. The script generates all examples directly, so it requires no third-party dataset or checkpoint. Results concern these artificial sequences and this small model.

- [CPU evaluation](evidence/phase2-cpu.json)
- [CUDA evaluation](evidence/phase2-cuda.json)
