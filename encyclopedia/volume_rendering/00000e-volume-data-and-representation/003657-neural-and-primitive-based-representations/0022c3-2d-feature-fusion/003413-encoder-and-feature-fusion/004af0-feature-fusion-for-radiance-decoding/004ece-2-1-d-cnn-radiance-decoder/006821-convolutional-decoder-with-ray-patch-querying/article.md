# Convolutional Decoder with Ray-Patch Querying

Also called: RP-DeFiNe decoder, RP-OSRT decoder, RP-SRT decoder

## Overview
The Convolutional Decoder with Ray-Patch Querying is a multi-scale upsampling architecture that generates final image outputs from latent feature representations by integrating Ray-Patch querying [S1, unofficial]. It differs from learned up-sampling or attention-based upsamplers by using fixed nearest-neighbour interpolation combined with convolutional blocks and batch normalization [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A latent feature map with 128 channels [S1, unofficial].
*   **Output:** The ultimate output image $\tilde{I}_t$ [S1, unofficial].

**Data Structures**
*   **Feature Map:** A 3D tensor $F \in \mathbb{R}^{H \times W \times C}$, where $H, W$ are spatial dimensions and $C$ is the channel count [S1, unofficial].
*   **Preliminary Output:** An intermediate tensor $P_i$ generated at each stage $i$ [S1, unofficial].

**Parameters**
*   **Patch size $k$:** Determines the number of upsampling blocks $N = \log_2 k$; for $k=8$ ($2^3$), exactly 3 blocks are used [S1, unofficial].
*   **Initial channel count:** Fixed at $C_0 = 128$ channels at the input of the decoder [S1, unofficial].
*   **Preliminary channel count $c$:** Fixed at 128 channels to match the initial input and enable skip connections [S1, unofficial].
*   **Channel scaling factor:** Halved per block [S1, unofficial].
*   **Spatial scaling factor:** Doubled per block via nearest neighbour up-sampling [S1, unofficial].

**Algorithm Steps**
1. Initialize the decoder with a feature map $F$ of 128 channels [S1, unofficial].
2. For each upsampling block $i$ from $0$ to $N-1$:
   a. Precede the block with a convolutional layer that generates a preliminary output $P_i$ with $c$ channels [S1, unofficial].
   b. If $i > 0$, add $P_i$ to the preliminary output from the preceding block $P_{i-1}$ [S1, unofficial].
   c. Up-scale the sum by doubling its spatial dimensions using nearest-neighbour interpolation [S1, unofficial].
   d. Apply a convolutional layer, followed by batch normalization, and a leaky ReLU activation function [S1, unofficial].
   e. Store $P_i$ as $P_{i-1}$ for the next iteration [S1, unofficial].
3. After the final block, apply a convolutional layer to transform the output into a $c$-channel result [S1, unofficial].
4. Add the final $c$-channel result to the preliminary output from the last block ($P_{N-1}$) to generate the ultimate output $\tilde{I}_t$ [S1, unofficial].

**Formulas**
*   Number of blocks: $N = \log_2 k$ [S1, unofficial].
*   Spatial dimensions: $H_{i+1} = 2 H_i$, $W_{i+1} = 2 W_i$ [S1, unofficial].
*   Channel dimensions: $C_{i+1} = C_i / 2$ [S1, unofficial].
*   Preliminary output: $P_i = \text{Conv}(F_i; \text{out\_ch}=c)$ [S1, unofficial].
*   Skip connection: $P_i \leftarrow P_i + P_{i-1}$ (for $i>0$) [S1, unofficial].
*   Final output: $\tilde{I}_t = \text{Conv}(F_{N}; \text{out\_ch}=c) + P_{N-1}$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   When $i=0$, skip the addition step as no preceding preliminary output exists [S1, unofficial].
*   The patch size $k$ must be a power of 2 to ensure integer block counts [S1, unofficial].
*   Channel counts must remain even throughout the halving process to avoid fractional channel dimensions [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch.nn.functional as F

def convolutional_decoder_with_ray_patch_querying(F_in, patch_size_k=8):
    c = 128  # Preliminary channel count
    N = int(patch_size_k.bit_length() - 1)  # log2(k)
    P_prev = None
    
    for i in range(N):
        # 2a. Generate preliminary output with c channels
        P_curr = F.conv2d(F_in, weight=None, bias=None)
        
        # 2b. Add preceding preliminary output
        if P_prev is not None:
            P_curr = P_curr + P_prev
            
        # 2c. Up-scale spatial dimensions by factor of 2
        F_in = F.interpolate(P_curr, scale_factor=2, mode='nearest')
        
        # 2d. Convolution, Batch Norm, Leaky ReLU
        out_ch = F_in.shape[1] // 2
        F_in = F.conv2d(F_in, weight=None, bias=None)
        F_in = F.batch_norm(F_in)
        F_in = F.leaky_relu(F_in, negative_slope=0.2)
        
        # 2e. Update previous preliminary output
        P_prev = P_curr
        
    # 3. Final convolution to c channels
    final_result = F.conv2d(F_in, weight=None, bias=None)
    
    # 4. Add to last preliminary output
    I_tilde = final_result + P_prev
    
    return I_tilde
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** The use of normalization after the convolutional layers speeds up convergence and elevates the plateau value [S1, unofficial].
*   **Strengths and Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Suitable when fixed nearest-neighbour interpolation is preferred over learned or attention-based upsamplers [S1, unofficial].

## Background
The method is based on GIRAFFE’s decoder [35] [S1, unofficial]. It was adapted for Ray-Patch querying in the context of Light Field Transformers [S1, unofficial]. The training schedule was adapted to accelerate convergence with a linear decay to $4 \times 10^{-5}$ over 300k steps [S1, unofficial].

## Sources
[S1] Ray-Patch: An Efficient Decoder for Light Field Transformers, https://doi.org/10.48550/arXiv.2305.09566, fetched 2026-10-29 (unofficial)
