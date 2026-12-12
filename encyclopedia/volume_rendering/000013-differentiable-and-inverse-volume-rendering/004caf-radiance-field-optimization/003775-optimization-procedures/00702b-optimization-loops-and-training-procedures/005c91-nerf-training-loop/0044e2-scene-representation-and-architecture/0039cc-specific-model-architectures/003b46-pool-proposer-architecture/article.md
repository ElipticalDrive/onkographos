# Pool proposer architecture

Also called: Pooling-based proposer

## Overview
The Pool proposer is a trainable neural network component used in NeRF-ID to generate fine-grained sample positions for volume rendering [S1, unofficial]. It builds on [Specific Model Architectures](8585-specific-model-architectures.md) by processing coarse features from a previous sampling stage to propose new sample locations, addressing the need for adaptive sampling in differentiable volume rendering [S1, unofficial]. It uses a bottleneck fully connected layer and sums sinusoidal positional encodings with features [S1, unofficial]. It exhibits higher variance and worse performance on specific complex scenes compared to the MLPMix proposer [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** $N_c = 64$ coarse features $\mathbf{f}_i$ and their corresponding 3D positions $\mathbf{x}_i$ for $i=1 \dots N_c$ [S1, unofficial].
*   **Output:** $N_f = 128$ proposed 3D positions $\mathbf{x}'_j$ for $j=1 \dots N_f$ [S1, unofficial].

**Data Structures:**
The architecture assumes fixed counts of $N_c=64$ coarse samples and $N_f=128$ fine proposals [S1, unofficial]. The core operation is a single fully connected (FC) layer with a bottleneck size of $256 \times 256$ [S1, unofficial].

**Steps:**
1.  **Positional Encoding:** Compute sinusoidal positional encodings for each coarse position $\mathbf{x}_i$ [S1, unofficial].
2.  **Feature Summation:** Sum the positional encodings with the coarse features [S1, unofficial].
3.  **Bottleneck Projection:** Apply the single $256 \times 256$ fully connected layer to the summed features [S1, unofficial].
4.  **Proposal Generation:** The processed features are used to generate the $N_f=128$ proposals [S1, unofficial]. The exact mapping from the bottleneck output to the final 3D positions is not detailed in the sources beyond the bottleneck structure itself [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   $N_c = 64$ (coarse samples)
*   $N_f = 128$ (fine proposals)
*   Bottleneck size: $256 \times 256$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Blind Proposer:** Ignoring input coarse features and always outputting the same proposals performs poorly, showing that relying on feature content is necessary [S1, unofficial].
*   **No-position Proposer:** Ignoring the 3D positions of coarse samples performs badly on Blender scenes because it becomes insensitive to feature ordering (e.g., producing identical proposals for colinear rays of opposite directionality) [S1, unofficial]. It remains competitive on LLFF-NeRF scenes, which are forward-facing [S1, unofficial].

## Subtopics

### MLPMix Proposer
The MLPMix proposer is an alternative architecture that uses a multi-layer perceptron mixing mechanism instead of the Pool proposer's bottleneck summation [S1, unofficial]. It is preferred over the Transformer proposer due to the Transformer's inferior performance on scenes like Blender: Ficus, Blender: Lego, and LLFF-NeRF: T-Rex, as well as unstable training curves [S1, unofficial]. MLPMix and Pool are generally on par, but MLPMix is more stable [S1, unofficial].

## Operating characteristics
*   **Complexity:** The most expensive operations are those applied to each of the $N_c=64$ coarse features before average pooling [S1, unofficial]. The bottleneck is a single $256 \times 256$ FC layer [S1, unofficial]. This additional cost is considered negligible compared to the 8 such layers in the NeRF backbone applied to $N_c + N_c + N_f = 2048$ vectors [S1, unofficial].
*   **Performance:** Pool and MLPMix tend to be the best performing proposers [S1, unofficial]. However, Pool has higher variance and is significantly worse on Blender: Materials and Blender: Mic scenes compared to MLPMix [S1, unofficial].
*   **Strengths and Limitations:** Pool and MLPMix provide stable training and high PSNR, but Pool exhibits higher variance across runs [S1, unofficial]. Transformer proposers are more expensive due to the lack of pooling and suffer from instability and lower performance on specific scenes [S1, unofficial].
*   **When to use:** Choose Pool or MLPMix for stable training and high reconstruction quality; avoid Transformer due to instability and inferior performance on certain scenes [S1, unofficial].

## Background
The Pool proposer was introduced in the NeRF-ID paper as part of a study on learning to sample for view synthesis [S1, unofficial]. It was evaluated against Transformer and MLPMix proposers to determine the optimal architecture for generating fine samples from coarse features [S1, unofficial].

## Sources
[S1] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
