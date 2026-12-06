"""Count unique default decoder parameters by architecture component."""
from collections import Counter
import json

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM


def main():
    model = OmegaDecoderLM(OmegaConfig())
    counts = Counter()
    for name, parameter in model.named_parameters():
        if name.startswith('token_embedding.'):
            component = 'Tied embedding and head'
        elif '.attention.' in name:
            component = 'Attention'
        elif '.swiglu.' in name:
            component = 'SwiGLU'
        else:
            assert name.endswith('norm.weight'), name
            component = 'RMSNorm'
        counts[component] += parameter.numel()
    assert model.lm_head.weight is model.token_embedding.weight
    print(json.dumps({'groups': counts, 'total_unique': sum(counts.values()), 'tied': True}, indent=2))


if __name__ == '__main__':
    main()
