# Pool proposer architecture

Also called: Pooling-based proposer

## Overview
The Pool proposer architecture is a trainable network component used in differentiable volume rendering to generate fine sampling positions from coarse features [S1, unofficial]. It solves the problem of adaptive ray sampling by learning to propose high-density regions for the fine network, improving reconstruction quality over uniform sampling [S1, unofficial]. It is distinguished from its sibling [MLPMix Proposer](8585-specific-model-architectures.md#mlpmix-proposer) by using a bottleneck fully connected layer with summed sinusoidal positional encodings, whereas MLPMix uses a different mixing mechanism [S1, unofficial]. It is preferred over the [Transformer proposer](8585-specific-model-architectures.md#transformer-proposer), which exhibits significantly worse performance on specific scenes and unstable training curves [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: $N_c = 64$ coarse features (vectors) derived from the coarse network [S1, unofficial].
*   Output: $N_f = 128$ proposed fine sampling positions (and associated features) [S1, unofficial].

**Data Structures:**
*   Coarse features: Tensor of shape $(N_c, D)$, where $D$ is the feature dimension [S1, unofficial].
*   Bottleneck Layer: A single fully connected (FC) layer with dimensions $256 \times 256$ [S1, unofficial].
*   Positional Encoding: Sinusoidal positional encodings summed with the features [S1, unofficial].

**Steps:**
1.  **Positional Encoding:** Compute sinusoidal positional encodings for the input coarse features [S1, unofficial].
2.  **Summation:** Sum the positional encodings with the coarse features [S1, unofficial].
3.  **Bottleneck Projection:** Pass the summed features through a single fully connected layer of size $256 \times 256$ [S1, unofficial].
4.  **Proposal Generation:** The bottleneck output is used to generate $N_f = 128$ fine proposals [S1, unofficial].

**Parameters:**
*   $N_c = 64$ (number of coarse samples) [S1, unofficial].
*   $N_f = 128$ (number of proposals) [S1, unofficial].
*   Bottleneck size: $256 \times 256$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Blind Proposer:** Ignoring input coarse features (always outputting the same proposals) results in poor performance, proving that input dependence is necessary [S1, unofficial].
*   **No-position Proposer:** Ignoring the positions of coarse samples along the ray leads to poor performance on Blender scenes because the model becomes insensitive to feature ordering (e.g., producing identical proposals for colinear rays of opposite directionality) [S1, unofficial]. It remains competitive on LLFF-NeRF scenes, which are forward-facing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pool_proposer(coarse_features, positions):
    """
    coarse_features: Tensor of shape (Nc, D)
    positions: Tensor of shape (Nc, 3)
    """
    Nc = 64
    D = len(coarse_features[0])
    
    # 1. Compute sinusoidal positional encodings [G]
    pe = positional_encoding(positions, D)
    
    # 2. Sum positional encodings with features
    summed = [f + p for f, p in zip(coarse_features, pe)]
    
    # 3. Apply bottleneck fully connected layer (256x256) [S1, unofficial]
    # [G] W is a learned weight matrix of shape (256, 256), b is a bias vector of shape (256)
    bottleneck_out = [sum(summed[j] * W[j][k] for j in range(256)) + b[k] for k in range(256)]
    
    # 4. Generate Nf=128 proposals
    # [S1, unofficial] The exact mapping from bottleneck output to 128 proposals is not specified in the sources.
    proposals = bottleneck_out
    
    return proposals

def positional_encoding(positions, dim):
    # [G] Standard NeRF positional encoding
    out = []
    for i in range(dim):
        out.append(math.sin(positions * (10000 ** (2 * (i // 2) / dim))))
    return out
```

## Subtopics

### MLPMix Proposer
The MLPMix proposer is an alternative architecture that uses a different mixing mechanism than the Pool proposer [S1, unofficial]. It is preferred over the Transformer proposer because the Transformer exhibits significantly worse performance on specific scenes (Blender: Ficus, Blender: Lego, LLFF-NeRF: T-Rex) and unstable training curves [S1, unofficial]. MLPMix and Pool are generally on par, but Pool has higher variance [S1, unofficial].

### Transformer Proposer
The Transformer proposer is a trainable architecture that uses self-attention mechanisms [S1, unofficial]. It is inferior to Pool and MLPMix due to significantly worse performance on specific scenes (Blender: Ficus, Blender: Lego, LLFF-NeRF: T-Rex) and unstable training curves [S1, unofficial]. It is also more expensive due to the lack of pooling operations [S1, unofficial].

## Operating characteristics
*   **Complexity:** The most expensive operations are applied to each of the $N_c = 64$ coarse features before average pooling [S1, unofficial]. The bottleneck is a single FC layer of size $256 \times 256$ [S1, unofficial]. This is negligible compared to the NeRF backbone, which applies 8 such layers on a total of $8 \times (N_c + N_c + N_f) = 2048$ vectors [S1, unofficial].
*   **Performance:** Pool and MLPMix proposers tend to be the best performing, but Pool has higher variance and is significantly worse on Blender: Materials and Blender: Mic scenes [S1, unofficial].
*   **Comparison:** The Transformer proposer is more expensive and performs worse than Pool and MLPMix [S1, unofficial].

## Background
The Pool proposer architecture is part of the NeRF-ID framework, which uses a trainable proposer network to improve upon the original NeRF sampling strategy [S1, unofficial]. It assumes $N_c = 64$ coarse samples and $N_f = 128$ proposals, consistent with the original NeRF [S1, unofficial].

## Sources
[S1] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
