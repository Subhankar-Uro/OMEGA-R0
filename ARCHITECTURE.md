# Model, training and recovery

The R0 training path separates token preparation, the decoder and the optimizer. The public code uses six decoder blocks at the default configuration, with 256 hidden features, eight query heads, two KV heads and a 16,384-token vocabulary. The default pass and the smaller training studies exercise different configurations.

~~~mermaid
flowchart TD
  A[Token IDs and shifted targets] --> B[Token embedding]
  B --> C[RMSNorm and GQA with rotary positions]
  C --> D[Residual update]
  D --> E[RMSNorm and SwiGLU]
  E --> F[Residual update and tied output head]
  F --> G[Cross-entropy and optimizer]
  G --> H[Checkpoint save and restore]
  H --> I[Exact continuation test]
~~~

[Model source](src/omega/model/model.py) · [Training step](src/omega/training/step.py) · [Checkpoint code](src/omega/training/checkpoint.py)

The token-based schedule counts training tokens. The precision helper exposes mixed-precision training; the reported default and qualification evidence should be quoted with the dtype from the JSON. Checkpoint tests exercise deterministic restoration of training state for the tested sequence, including optimizer/schedule and random state where applicable. Reproduction uses generated inputs and the locked CPU or CUDA environments.

**Engineering trade-off.** Shared key/value heads change parameter and state size while maintaining separate query heads. That implementation decision can be inspected directly. A fair next comparison would hold data, architecture size, optimizer budget and split fixed, then measure both quality and compute. The promising synthetic result does not answer that comparison.

**Scope and practical value.** R0 is a neural foundation for a broader cognitive intelligence research project. The training runner makes small experiments and repeatable checkpoint recovery inspectable. It suggests a way to test changes at low compute cost before spending on larger runs. Language competence, larger-scale efficiency and cognitive subsystems are unevaluated by this release.
