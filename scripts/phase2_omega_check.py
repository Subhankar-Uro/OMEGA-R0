"""Bounded synthetic evaluation separated from the fixed-batch overfit check."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from omega.experiments.tiny_overfit import run_tiny_overfit_experiment, tiny_overfit_config
from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.step import train_step


def sequences():
    train, held = [], []
    for first in range(32):
        for stride in (1, 3, 5, 7, 9, 11):
            row = [(first + j * stride) % 32 for j in range(16)]
            target = held if (first + stride) % 5 == 0 else train
            target.append(row)
    return torch.tensor(train), torch.tensor(held)


def score(model, sequence):
    model.eval()
    with torch.inference_mode():
        predictions = model(sequence[:, :-1])
        labels = sequence[:, 1:]
        guesses = predictions.argmax(dim=-1)
        return {
            "loss": float(F.cross_entropy(predictions.transpose(1, 2), labels)),
            "accuracy": float((guesses == labels).float().mean()),
            "after_two_tokens_accuracy": float((guesses[:, 1:] == labels[:, 1:]).float().mean()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1816)
    architecture = OmegaDecoderLM(OmegaConfig()).eval().to(args.device)
    with torch.inference_mode():
        output = architecture(torch.arange(16, device=args.device).unsqueeze(0))
    default = {"parameters": sum(p.numel() for p in architecture.parameters()), "shape": list(output.shape)}
    assert output.shape == (1, 16, 16384) and torch.isfinite(output).all()
    del architecture, output
    tiny = run_tiny_overfit_experiment(device=args.device)
    assert tiny.passed

    torch.manual_seed(1816)
    train, held = (rows.to(args.device) for rows in sequences())
    model = OmegaDecoderLM(tiny_overfit_config()).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    before = score(model, held)
    order = torch.Generator().manual_seed(1816)
    for _ in range(80):
        indices = torch.randint(len(train), (16,), generator=order).to(args.device)
        model.train()
        train_step(model, optimizer, train[indices], max_grad_norm=1.0)

    payload = {
        "device": args.device,
        "default_forward": default,
        "tiny_overfit": {"steps": tiny.final.step, "initial_loss": tiny.initial.loss, "final_loss": tiny.final.loss},
        "held_out": {
            "training_sequences": len(train), "held_out_sequences": len(held),
            "steps": 80, "batch": 16, "sequence_length": 16,
            "uniform_accuracy": 1 / 32,
            "oracle_after_two_tokens_accuracy": 1.0,
            "initial": before, "final": score(model, held),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
