# Multi-View Density Control Criterion

Also called: Absolute-gradient split proxy, FastGS criterion, Multi-view Adaptive Density Control (ADC)

## Overview
The Multi-View Density Control Criterion is a densification strategy for 3D Gaussian Splatting that resolves invalid vector arithmetic when applying standard Adaptive Density Control (ADC) to multi-view training [S1, unofficial]. Standard ADC sums 2D positional gradients from pixels covering a Gaussian, but in multi-view training a single Gaussian projects onto multiple image planes and adding 2D gradient vectors from different view spaces is mathematically invalid [S1, unofficial]. This criterion replaces vector addition with the summation of squared gradient norms, ensuring the error metric correctly reflects total gradient magnitude across all views [S1, unofficial]. It yields higher reconstruction quality with fewer primitives compared to standard positional-gradient rules [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** The set of active Gaussians $\mathcal{G}$, the set of $N$ viewpoints used in the current training iteration, the rendering loss $L$, and the gradients $\nabla_{\mathbf{p}_{i,\pi}} L$ of the loss with respect to the 2D position $\mathbf{p}_{i,\pi}$ of Gaussian $i$ in view $\pi$ [S1, unofficial].
- **Output:** A scalar score $E_1(G)_i$ for each Gaussian $i$, used to determine if it should be split or cloned [S1, unofficial].

**Data Structures:**
- **Gaussian State:** Each Gaussian $i$ maintains a cumulative error score $E_1(G)_i$, initialized to zero at the start of each densification cycle [G].
- **Gradient Storage:** Gradients are stored as 2D vectors $\nabla_{\mathbf{p}} L \in \mathbb{R}^2$ for each pixel $\pi$ that projects onto the Gaussian [G].

**Steps:**
1. **Initialize Scores:** For each Gaussian $i \in \mathcal{G}$, set $E_1(G)_i = 0$ [G].
2. **Iterate Views:** For each viewpoint $k$ in the current set of $N$ active viewpoints:
    a. Identify all pixels $\pi$ that are covered by Gaussian $i$ during rendering [G].
    b. For each such pixel, retrieve the 2D positional gradient $\nabla_{\pi} L$ with respect to the Gaussian's 2D center [S1, unofficial].
    c. Compute the squared Euclidean norm of this gradient: $\|\nabla_{\pi} L\|^2$ [S1, unofficial].
    d. Add this squared norm to the Gaussian's cumulative score: $E_1(G)_i \leftarrow E_1(G)_i + \|\nabla_{\pi} L\|^2$ [S1, unofficial].
3. **Finalize Score:** The final score $E_1(G)_i$ is the sum of squared gradient norms over all pixels and all views [S1, unofficial].
4. **Densification Decision:** Compare $E_1(G)_i$ against a threshold or rank among all Gaussians [G]. If the score exceeds the threshold or is in the top percentile, mark Gaussian $i$ for splitting or cloning according to [Splitting Mechanics and Density Preservation](16227-splitting-mechanics-and-density-preservation.md) [G].

**Formula:**
The error metric $E_1(G)$ for a Gaussian $G$ is defined as:
$$ E_1(G) = \sum_{k=1}^{N} \sum_{\pi \in V_k} \|\nabla_{\pi} L\|^2 $$
Where:
- $N$ is the number of viewpoints [S1, unofficial].
- $V_k$ is the set of pixels in viewpoint $k$ that are covered by the Gaussian [S1, unofficial].
- $\nabla_{\pi} L$ is the gradient of the loss with respect to the 2D position of the Gaussian at pixel $\pi$ [S1, unofficial].
- $\|\cdot\|$ denotes the Euclidean norm [S1, unofficial].

**Parameters:**
- **Threshold:** The specific threshold value for $E_1(G)$ is not explicitly defined in the sources as a fixed constant; it is typically determined by ranking or a percentile cutoff similar to standard ADC [G].
- **View Sampling:** The method assumes a fixed number of images are used per iteration (e.g., 4) to balance computational cost [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Invalid Vector Addition:** The primary pitfall avoided by this method is the addition of 2D gradient vectors from different view spaces [S1, unofficial]. Standard ADC sums $\sum \nabla_{\pi} L$, which can result in a zero vector even if the underlying 3D gradients are significant, because the 2D vectors point in different directions in their respective image planes [S1, unofficial].
- **Precision:** Squared norms are always non-negative, preventing cancellation errors [G]. However, large gradient values may require floating-point precision considerations if scores accumulate rapidly [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multiview_density_score(gaussians, views, pixel_gradients):
    """
    Compute the Multi-View Density Control Criterion score for each Gaussian.
    
    Args:
        gaussians: List of Gaussian objects, each with an attribute 'score' initialized to 0.
        views: List of view indices or objects representing the active viewpoints.
        pixel_gradients: A dictionary mapping (gaussian_id, view_id, pixel_id) 
                         to the 2D gradient vector [dx, dy].
    Returns:
        Updated list of Gaussians with their 'score' field populated.
    """
    for g in gaussians:
        g.score = 0.0
        
    for view in views:
        for g in gaussians:
            # Standard splatting rasterizer outputs a list of pixels covering each Gaussian per view
            covering_pixels = g.covering_pixels_in_view[view]
            
            for pixel in covering_pixels:
                grad_vec = pixel_gradients[(g.id, view.id, pixel.id)]
                squared_norm = grad_vec[0]**2 + grad_vec[1]**2
                g.score += squared_norm
                
    return gaussians
```

## Subtopics

### DS Threshold (DSTH)
A hyperparameter threshold that controls the densification constraints of Gaussians in the context of the Multi-View Density Control Criterion [S3, unofficial]. Increasing the DSTH imposes stricter constraints, which reduces the number of Gaussians (NGS), rendering quality, and training time [S3, unofficial]. The default value is 30 [S3, unofficial]. For the playroom scene in the DeepBlending dataset, it is set to 60, while other scenes use 30 [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On the "garden" scene, the multi-view criterion yields 0.67 dB higher PSNR and 0.028 lower LPIPS on average, while using 28% fewer primitives than the standard positional-gradient rule [S2, unofficial]. Specifically, it produced 148,658 primitives with a PSNR of 27.06 and LPIPS of 0.1247, compared to 240,075 primitives with a PSNR of 26.83 and LPIPS of 0.1303 for the standard method [S2, unofficial].
- **Strengths:** Resolves the invalid arithmetic issue in multi-view training, leading to more accurate densification decisions and better reconstruction quality with fewer primitives [S1, unofficial].
- **Limitations:** Relies on the accuracy of the 2D positional gradients [G]. If gradients are noisy or poorly estimated, the squared norm sum may still be misleading [G].
- **When to Use:** Applied during teacher training phase to control primitive count and distribution [S2, unofficial].

## Background
The Multi-View Density Control Criterion was proposed to address a fundamental flaw in applying standard 3D Gaussian Splatting densification to multi-view training scenarios [S1, unofficial]. Standard Adaptive Density Control (ADC) sums 2D positional gradients, which is invalid when gradients come from different image planes [S1, unofficial]. The method was introduced in the context of efficient multi-view training for 3D Gaussian Splatting [S1, unofficial]. It has been applied during teacher training phases to control primitive count and distribution [S2, unofficial].

## Sources
[S1] Efficient multi-view training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2506.12727, fetched 2026-10-26 (unofficial)
[S2] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S3] Loss-Guided Density Control and Efficient Backward Optimisation for Compact Gaussian Splatting, https://doi.org/10.21203/rs.3.rs-10572680/v1, fetched 2026-10-26 (unofficial)
