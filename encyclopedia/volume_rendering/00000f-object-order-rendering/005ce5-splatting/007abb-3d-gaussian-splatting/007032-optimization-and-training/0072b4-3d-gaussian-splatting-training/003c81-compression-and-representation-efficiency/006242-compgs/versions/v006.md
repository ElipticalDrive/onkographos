# CompGS
Also called: Efficient 3D Scene Representation via Compressed Gaussian Splatting
## Overview
CompGS is a compression method for 3D Gaussian Splatting that reduces storage and transmission costs by introducing a hybrid primitive structure [S1]. It solves the redundancy problem in standard Gaussian representations by using a subset of "anchor" primitives to predict the attributes of "coupled" primitives, storing only compact residuals [S1]. It sets itself apart from sibling methods by explicitly modeling the dependency between primitives rather than relying solely on quantization or pruning, achieving higher compression ratios through entropy-constrained rate-distortion optimization [S1].
## How it works
**Inputs and Outputs:**
- Input: A trained set of 3D Gaussians $\{G_i\}$ with attributes $\{\mathbf{p}_i, \mathbf{q}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_{i, lm}\}$ [G].
- Output: A compressed bitstream containing anchor attributes, coupled residuals, and entropy coding tables [S1].

**Data Structures:**
The method partitions the Gaussian set into two disjoint subsets: Anchors ($\mathcal{A}$) and Coupled ($\mathcal{C}$) [S1].
1. **Anchor Primitives:** Store full attributes [S1].
   - Fields: $\mathbf{p}_a, \mathbf{q}_a, \mathbf{s}_a, \alpha_a, \mathbf{c}_{a, lm}$ for $a \in \mathcal{A}$ [S1].
2. **Coupled Primitives:** Store residuals relative to a predicted anchor [S1].
   - Fields: Anchor index $idx_a$, and residuals $\Delta \mathbf{p}, \Delta \mathbf{q}, \Delta \mathbf{s}, \Delta \alpha, \Delta \mathbf{c}$ [S1].
   - Note: Quaternion residuals require careful handling to maintain normalization [G].

**Algorithm Steps:**
1. **Partitioning:** Assign each Gaussian $i$ to either $\mathcal{A}$ or $\mathcal{C}$ [S1]. If $i \in \mathcal{C}$, select an anchor $a \in \mathcal{A}$ that minimizes the prediction error [S1].
2. **Prediction:** Compute predicted attributes for coupled primitive $i$ using anchor $a$ [S1]. The exact prediction function and residual encoding scheme are not given in the sources.
3. **Residual Calculation:** Compute residuals $\mathbf{r}_i = \text{Attr}_i - \hat{\text{Attr}}_i$ [S1].
4. **Rate-Distortion Optimization:** Solve for the partition and anchor assignments by minimizing the Lagrangian cost:
   $$ J = D + \lambda R $$
   Where:
   - $D$ is the rendering distortion between the original and reconstructed scene [S1].
   - $R$ is the total bit rate, modeled via entropy estimation of the residuals and anchor indices [S1].
   - $\lambda$ is the rate-distortion trade-off parameter [S1].
5. **Entropy Coding:** Encode anchors and residuals using arithmetic coding based on estimated probability distributions of the residuals [S1].

**Parameters:**
- $\lambda$: Controls the compression level. Higher $\lambda$ yields higher compression but lower fidelity [S1].
- Anchor Ratio: The fraction of primitives designated as anchors. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Quaternion Normalization:** Residuals must be applied correctly to maintain unit quaternion constraints [G].
- **Anchor Selection:** Poor anchor selection leads to large residuals with high entropy, negating compression gains [S1].
- **Degenerate Input:** If all Gaussians are identical, a single anchor suffices [G].

## Subtopics

### [PCGS (Progressive Compression of 3D Gaussian Splatting)](20013-pcgs-progressive-compression-of-3d-gaussian-splatting.md)
PCGS is a progressive compression framework for 3D Gaussian Splatting (3DGS) that jointly and adaptively controls both the quantity and quality of anchor primitives to enable effective progressivity for on-demand applications. Unlike single-rate compression methods or progressive methods that only adjust quantity, PCGS allows incremental bitstreams to refine fidelity by decoding additional anchors and progressively refining existing ones. It builds on [CompGS](18575-compgs.md) via the Scaffold-GS representation and improves upon [HAC++](hacpp.md) by introducing a quantization context model that exploits correlations across progressive levels.

## Operating characteristics
**Time and Memory Complexity:**
- Training: Higher than standard 3DGS due to the joint optimization of partitioning and residuals [S1].
- Memory: Significantly reduced compared to uncompressed 3DGS, depending on the anchor ratio and residual magnitude [S1].
- Rendering: Similar to standard 3DGS, as the hybrid structure is resolved during the decoding phase or handled by the renderer if residuals are applied on-the-fly [G].

**Measured Performance:**
- Specific bitrate and PSNR/LPIPS metrics are not provided in the sources [S1]. The method is described as achieving "compact residual representations" and enhancing "compactness" [S1].

**Strengths and Limitations:**
- **Strengths:** High compression ratios due to spatial correlation exploitation; flexible rate control via $\lambda$ [S1].
- **Limitations:** Increased training complexity; sensitivity to anchor selection quality [S1].

**When to Use:**
- Use when storage or bandwidth is constrained and high compression ratios are prioritized over training speed [S1].
- Avoid when real-time training or minimal implementation complexity is required [G].

## Background
CompGS was introduced in the paper "CompGS: Efficient 3D Scene Representation via Compressed Gaussian Splatting" [S1]. It addresses the high memory footprint of 3D Gaussian Splatting by leveraging the redundancy among nearby Gaussians [S1]. The method is part of the broader family of 3DGS compression techniques, distinct from pruning-based methods and feature-plane based methods [S1].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
