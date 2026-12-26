# CompGS
Also called: Efficient 3D Scene Representation via Compressed Gaussian Splatting
## Overview
CompGS is a compression method for 3D Gaussian Splatting that reduces storage and transmission costs by introducing a hybrid primitive structure [S1]. It addresses redundancy in standard Gaussian representations by designating a subset of primitives as "anchors" to predict the attributes of "coupled" primitives, storing only compact residuals [S1]. The method employs a rate-constrained optimization scheme that jointly minimizes rendering distortion and bit rate, with the bit rate modeled via entropy estimation [S1].
## How it works
**Inputs and Outputs:**
- Input: A trained set of 3D Gaussians $\{G_i\}$ with attributes $\{\mathbf{p}_i, \mathbf{q}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_{i, lm}\}$ [G].
- Output: Compressed representation of anchor attributes and coupled residuals [S1].

**Data Structures:**
The method organizes the Gaussian set into a hybrid primitive structure consisting of anchor primitives and coupled primitives [S1].
1. **Anchor Primitives:** Serve as reference points for attribute prediction [S1].
2. **Coupled Primitives:** Store compact residual representations relative to their predicted anchor attributes [S1].
Exact attribute storage formats and residual fields are not given in the sources [S1].

**Algorithm Steps:**
1. **Partitioning:** Assign each Gaussian to either the anchor set or the coupled set [S1]. The exact partitioning algorithm is not given in the sources [S1].
2. **Prediction:** For each coupled primitive, predict its attributes using its assigned anchor primitive [S1]. The exact prediction function is not given in the sources [S1].
3. **Residual Calculation:** Compute the residuals between the original attributes and the predicted attributes for coupled primitives [S1].
4. **Rate-Distortion Optimization:** Apply a rate-constrained optimization scheme that jointly minimizes both rendering distortion and bit rate [S1].
5. **Entropy Modeling:** Model the bit rate of both anchor and coupled primitives by entropy estimation [S1].

**Formulas:**
The optimization minimizes a joint cost function combining rendering distortion and bit rate, where the bit rate is modeled via entropy estimation [S1].
$$ J = \mathcal{D} + \lambda \mathcal{R} $$
Where:
- $\mathcal{D}$ represents the rendering distortion between the original and reconstructed scene.
- $\mathcal{R}$ represents the total bit rate, estimated via entropy modeling of the residuals and anchor assignments.
- $\lambda$ is the rate-distortion trade-off parameter.
Exact mathematical formulations for $\mathcal{D}$, $\mathcal{R}$, and $\lambda$ are not given in the sources [S1].

**Parameters:**
- Rate-distortion trade-off parameter: Controls the balance between compression and fidelity. Not given in the sources [S1].
- Anchor ratio: The fraction of primitives designated as anchors. Not given in the sources [S1].

**Edge Cases and Pitfalls:**
- **Quaternion Normalization:** Residuals must be applied correctly to maintain unit quaternion constraints [G].
- **Degenerate Input:** If all Gaussians are identical, a single anchor suffices [G].
- **Precision:** Entropy estimation requires accurate probability modeling to avoid bit rate miscalculation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compgs_compress(gaussians):
    # 1. Partitioning: Assign Gaussians to anchor or coupled sets
    # Exact partitioning algorithm is not given in the sources.
    anchors = []
    coupled = []
    for g in gaussians:
        # Partition logic not specified
        pass

    # 2. Prediction: Predict coupled attributes from anchors
    # Exact prediction function is not given in the sources.
    predicted_coupled = []
    for c in coupled:
        # Prediction logic not specified
        pass

    # 3. Residual Calculation
    residuals = [c.attributes - p for c, p in zip(coupled, predicted_coupled)]

    # 4. Rate-Distortion Optimization
    # Jointly minimizes rendering distortion and bit rate
    # Exact optimization loop and loss formulation are not given in the sources.
    while not converged:
        # Optimization update logic not specified
        pass

    # 5. Entropy Modeling & Encoding
    # Model bit rate via entropy estimation
    # Encoding logic not specified
    return compressed_data
```
## Subtopics

### [PCGS (Progressive Compression of 3D Gaussian Splatting)](20013-pcgs-progressive-compression-of-3d-gaussian-splatting.md)
PCGS is a progressive compression framework for 3D Gaussian Splatting (3DGS) that jointly and adaptively controls both the quantity and quality of anchor primitives to enable effective progressivity for on-demand applications. Unlike single-rate compression methods or progressive methods that only adjust quantity, PCGS allows incremental bitstreams to refine fidelity by decoding additional anchors and progressively refining existing ones. It builds on [CompGS](18575-compgs.md) via the Scaffold-GS representation and improves upon [HAC++](hacpp.md) by introducing a quantization context model that exploits correlations across progressive levels.

## Operating characteristics
**Time and Memory Complexity:**
- Training: Not given in the sources [S1].
- Memory: Reduced compared to uncompressed 3DGS due to compact residual representations [S1].
- Rendering: Not given in the sources [S1].

**Measured Performance:**
- Specific bitrate and fidelity metrics are not provided in the sources [S1]. The method is described as achieving "compact residual representations" and enhancing "compactness" [S1].

**Strengths and Limitations:**
- **Strengths:** Exploits spatial correlation between primitives via anchor prediction; enables flexible rate control through joint optimization [S1].
- **Limitations:** Not given in the sources [S1].

**When to Use:**
- Use when storage or bandwidth is constrained and high compression ratios are prioritized [S1].
- Avoid when real-time training or minimal implementation complexity is required [G].

## Background
CompGS was introduced in the paper "CompGS: Efficient 3D Scene Representation via Compressed Gaussian Splatting" [S1]. It addresses the high memory footprint of 3D Gaussian Splatting by leveraging the redundancy among nearby Gaussians through a hybrid primitive structure [S1].
## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
