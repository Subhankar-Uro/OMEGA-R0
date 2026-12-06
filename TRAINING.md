# Training lifecycle and evidence gates

The training foundation exists to make experiments repeatable. A fixed dataset, model configuration and token budget are useful only if their optimizer and random states can be reconstructed at the interruption boundary.

~~~mermaid
flowchart TD
    A["Shift token batch and targets"] --> B["Forward and cross-entropy"]
    B --> C["Backward and gradient checks"]
    C --> D["Clipping and AdamW attempt"]
    D --> E["Record outcome and token schedule state"]
    E --> F["Checkpoint at a legal boundary"]
    F --> G["Restore model, optimizer, scheduler and RNG"]
    G --> H["Resume the same bounded run"]
~~~

The [training step](src/omega/training/step.py) coordinates loss, gradients and optimizer outcomes. [Optimizer groups](src/omega/training/optimizer.py) distinguish decay and non-decay parameters. The [schedule](src/omega/training/schedule.py) uses token progress, enabling comparisons under an explicit token budget. [Precision helpers](src/omega/training/precision.py) cover supported CPU/FP32 and CUDA mixed-precision paths, with a scaler when required by the configured mode. The published experiment table describes its specific measured precision and configuration.

The [checkpoint implementation](src/omega/training/checkpoint.py) records model and optimizer state, schedule and precision configuration, scaler state when present, and RNG state. On restore it validates compatible state and reconstructs continuation bindings. Save after a completed attempt boundary. Concurrent optimization and checkpoint saving fall outside the qualified contract. The tests compare bounded interruption/restart runs under the tested environment. Portability across devices or releases would need its own experiment.

## Roadmap

| Next question | Evidence needed to advance |
| --- | --- |
| Can the trainer compare model variants fairly at larger cost? | Record tokens, time, hardware, precision and failure accounting for a fixed-model baseline, then compare multiple matched seeds. |
| Will synthetic results survive changes to the data generator? | Freeze independent generators and held-out splits, compare simple rule and neural baselines, and keep all evaluation scopes separate. |
| When would a memory component improve behavior? | Start with a delayed-recall task, a no-memory control and fixed compute and data. Advance only with reproducible success beyond behavior available from the visible context. |
| Can other components integrate with the neural baseline? | Define explicit input/state boundaries, validate incremental additions with replay and bounded resource measurements, and keep unpublished designs outside this release. |

Engineering applications could include controlled trainer comparisons, debugging stateful failures and choosing where to spend larger compute budgets. No infrastructure savings, real-language competence or broader cognitive implementation have been established by this release.
