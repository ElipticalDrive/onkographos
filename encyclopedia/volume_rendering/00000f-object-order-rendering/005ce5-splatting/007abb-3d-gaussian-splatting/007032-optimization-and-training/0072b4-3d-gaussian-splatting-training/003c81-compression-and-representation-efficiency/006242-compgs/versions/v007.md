# CompGS
Also called: Efficient 3D Scene Representation via Compressed Gaussian Splatting
## Overview
CompGS is a compression method for 3D Gaussian Splatting that reduces storage and transmission costs by introducing a hybrid primitive structure [S1]. It solves the redundancy problem in standard Gaussian representations by using a subset of "anchor" primitives to predict the attributes of "coupled" primitives, storing only compact residuals [S1]. It sets itself apart from sibling methods by explicitly modeling the dependency between primitives rather than relying solely on quantization or pruning, achieving higher compression ratios through entropy-constrained rate-distortion optimization [S1].
## How it works
**Inputs and Outputs:**
- Input: A trained set of 3D Gaussians $\{G_i\}$ with attributes $\{\mathbf{p}_i, \mathbf{q}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_{i, lm}\}$ [G].
- Output: A compressed bitstream containing anchor attributes, coupled residuals, and entropy coding tables [S1].

**Data Structures:**
The method organizes the Gaussian set into a hybrid primitive structure consisting of anchor primitives and coupled primitives [S1].
1. **Anchor Primitives:** Serve as reference points for prediction [S1].
2. **Coupled Primitives:** Store compact residual representations relative to their predicted anchor attributes [S1].
Exact attribute storage formats and residual fields are not given in the sources.

**Algorithm Steps:**
1. **Partitioning:** Assign each Gaussian to either the anchor set or the coupled set [S1]. The exact partitioning algorithm is not given in the sources.
2. **Prediction:** For each coupled primitive, predict its attributes using its assigned anchor primitive [S1]. The exact prediction function is not given in the sources.
3. **Residual Calculation:** Compute the residuals between the original attributes and the predicted attributes for coupled primitives [S1].
4. **Rate-Distortion Optimization:** Apply a rate-constrained optimization scheme that jointly minimizes both rendering distortion and bit rate [S1].
5. **Entropy Modeling:** Model the bit rate of both anchor and coupled primitives by entropy estimation [S1].

**Formulas:**
The optimization minimizes a joint cost function combining rendering distortion $D$ and bit rate $R$, where $R$ is modeled via entropy estimation [S1].
$$ J = D + R $$
Where:
- $D$ is the rendering distortion between the original and reconstructed scene [S1].
- $R$ is the total bit rate, modeled via entropy estimation of the residuals and anchor indices [S1].

**Parameters:**
- Rate-distortion trade-off parameter: Controls the balance between compression and fidelity. Not given in the sources.
- Anchor ratio: The fraction of primitives designated as anchors. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Quaternion Normalization:** Residuals must be applied correctly to maintain unit quaternion constraints [G].
- **Degenerate Input:** If all Gaussians are identical, a single anchor suffices [G].
- **Precision:** Entropy estimation requires accurate probability modeling to avoid bit rate miscalculation [G].

## Subtopics

### [PCGS (Progressive Compression of 3D Gaussian Splatting)](20013-pcgs-progressive-compression-of-3d-gaussian-splatting.md)
PCGS is a progressive compression framework for 3D Gaussian Splatting (3DGS) that jointly and adaptively controls both the quantity and quality of anchor primitives to enable effective progressivity for on-demand applications. Unlike single-rate compression methods or progressive methods that only adjust quantity, PCGS allows incremental bitstreams to refine fidelity by decoding additional anchors and progressively refining existing ones. It builds on [CompGS](18575-compgs.md) via the Scaffold-GS representation and improves upon [HAC++](hacpp.md) by introducing a quantization context model that exploits correlations across progressive levels.

## Operating characteristics
**Time and Memory Complexity:**
- Training: Not given in the sources.
- Memory: Reduced compared to uncompressed 3DGS due to compact residual representations [S1].
- Rendering: Not given in the sources.

**Measured Performance:**
- Specific bitrate and fidelity metrics are not provided in the sources [S1]. The method is described as achieving "compact residual representations" and enhancing "compactness" [S1].

**Strengths and Limitations:**
- **Strengths:** Exploits spatial correlation between primitives via anchor prediction; enables flexible rate control through joint optimization [S1].
- **Limitations:** Requires joint optimization of partitioning and residuals, increasing implementation complexity [S1].

**When to Use:**
- Use when storage or bandwidth is constrained and high compression ratios are prioritized [S1].
- Avoid when real-time training or minimal implementation complexity is required [G].

## Background
CompGS was introduced in the paper "CompGS: Efficient 3D Scene Representation via Compressed Gaussian Splatting" [S1]. It addresses the high memory footprint of 3D Gaussian Splatting by leveraging the redundancy among nearby Gaussians through a hybrid primitive structure [S1]. The method is part of the broader family of 3DGS compression techniques, distinct from pruning-based methods and feature-plane based methods [S1].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
