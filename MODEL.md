# Inside OMEGA-R0-A

## Default decoder

| Setting | Value |
| --- | ---: |
| Vocabulary / context ceiling | 16,384 / 512 tokens |
| Decoder blocks / residual width | 6 / 256 |
| Query heads / KV heads / head width | 8 / 2 / 32 |
| SwiGLU intermediate width | 1,024 |
| RMSNorm epsilon / RoPE base | 1e-5 / 10,000 |
| Output projection | Tied to token embeddings |
| Unique trainable parameters | 9,899,264 |

The embedding converts integer token IDs into a 256-feature sequence. Each of the six blocks applies pre-normalized attention and a separate pre-normalized SwiGLU path, with a residual addition at each stage. Final RMSNorm feeds the tied vocabulary projection. Logits are returned with shape `[batch, sequence, vocabulary]`.

~~~mermaid
flowchart TD
    A["Token IDs"] --> B["Token embedding · width 256"]
    B --> C["1. RMSNorm → GQA with RoPE → residual add"]
    C --> D["2. RMSNorm → SwiGLU → residual add"]
    D --> E["Repeat the block × 6"]
    E --> F["Final RMSNorm"]
    F --> G["Tied output projection · vocabulary logits"]
~~~

## Grouped-query attention

There are eight query heads and only two projected key/value heads. Each group of four query heads uses the same K and V head. RoPE rotates query and key pairs at absolute positions before causal attention; values pass through the V projection without the rotation. The causal mask limits attention to available earlier tokens. Passing a nonzero start position offsets RoPE for the supplied chunk. Context from omitted tokens would require a future cache path.

~~~mermaid
flowchart TD
    X["Normalized hidden states"] --> Q0["Query heads 0–3"]
    X --> Q1["Query heads 4–7"]
    X --> K0["K/V head 0"]
    X --> K1["K/V head 1"]
    Q0 --> A0["Causal attention · group 0"]
    K0 --> A0
    Q1 --> A1["Causal attention · group 1"]
    K1 --> A1
    A0 --> O["Concatenate and output projection"]
    A1 --> O
~~~

| Component | Implementation and engineering purpose |
| --- | --- |
| RMSNorm | Scales each token's hidden vector by its root mean square, epsilon and a learned gain. Pre-normalization precedes each sub-layer. |
| RoPE | Rotates query/key channel pairs using token positions. The implementation validates head dimension and position boundaries. |
| SwiGLU | Computes a SiLU-gated product of two expanded projections, then projects back to width 256. It supplies most block parameters. |
| Weight tying | The output projection shares its parameter object with the embedding. It is counted once. |

## Parameter accounting

![Default parameter distribution showing tied embedding, attention, SwiGLU and RMSNorm](evidence/parameter-distribution.png)

| Group | Unique parameters | Calculation |
| --- | ---: | --- |
| Tied embedding and output head | 4,194,304 | 16,384 × 256 |
| Attention projections | 983,040 | 6 × (256 × 256 + 2 × 256 × 64 + 256 × 256) |
| SwiGLU projections | 4,718,592 | 6 × 3 × 256 × 1,024 |
| RMSNorm weights | 3,328 | (2 × 6 + 1) × 256 |
| Total | **9,899,264** | Unique parameter objects |

The values were checked by constructing `OmegaDecoderLM(OmegaConfig())` and counting `named_parameters()`. They exclude transient tensors, buffers and optimizer state. The [machine-readable count](evidence/parameter-distribution.json) and [count script](scripts/count_default_parameters.py) reproduce this accounting.

[Model](src/omega/model/model.py) · [Config](src/omega/model/config.py) · [Block](src/omega/model/block.py) · [Attention](src/omega/model/attention.py)
