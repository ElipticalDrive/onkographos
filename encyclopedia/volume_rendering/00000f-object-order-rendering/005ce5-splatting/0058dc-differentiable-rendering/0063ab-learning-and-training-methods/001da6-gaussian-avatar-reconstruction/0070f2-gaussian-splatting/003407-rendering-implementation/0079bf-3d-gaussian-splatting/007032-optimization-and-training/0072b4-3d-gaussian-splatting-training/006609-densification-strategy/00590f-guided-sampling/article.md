# Guided Sampling

Also called: Sparse point cloud densification with depth guidance

## Overview
Guided Sampling is a densification strategy for 3D Gaussian Splatting that addresses reconstruction artifacts in regions insufficiently covered by the initial sparse point cloud, such as distant backgrounds or dynamic elements like flames [S1]. It distinguishes itself from standard gradient-based splitting by explicitly sampling new Gaussian positions along the camera ray within a depth-guided range, rather than relying solely on positional gradients or local clustering [S1]. This method is particularly effective in mitigating blurring caused by the absence of accurate depth priors in sparse initialization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The maximum depth $d$ present in the current training view and a scaling factor $s$ [S1].
*   **Output:** A set of new Gaussian primitives added to the scene to fill geometric gaps [S1].

**Data Structures:**
The method operates on the existing Gaussian list [G]. New Gaussians are appended to this list after position generation [S1].

**Parameters:**
*   $d$: The maximum depth value present in the current training view [S1].
*   $s$: A scaling factor for the lower bound of the sampling range. Typically set to $0.7$ for most scenes [S1].

**Steps:**
1.  **Determine Sampling Range:** Calculate the lower bound $L = s \times d$ and the upper bound $U = 7.5 \times d$ [S1].
2.  **Sample Depth:** Uniformly sample a depth value $z$ from the interval $[L, U]$ [S1].
3.  **Add Noise:** Add small random noise $\epsilon$ to the sampled depth $z$ to prevent regular artifacts [S1].
4.  **Initialize Gaussian:** Create a new Gaussian primitive at the sampled depth [S1]. The source does not specify the exact pixel coordinates $(u, v)$ used for back-projection to 3D space, noting that this is context-dependent (e.g., derived from regions where the sparse cloud is insufficient) [G].
5.  **Pruning:** After densification and guided sampling steps, gradually prune Gaussians with small spatial opacity to keep the most representative Gaussians [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def guided_sampling(max_depth_d: float, scale_factor_s: float = 0.7, num_samples: int = 1) -> list[float]:
    """
    Generates new depth values for Gaussian densification using depth guidance.
    
    Args:
        max_depth_d: float, maximum depth in the training view
        scale_factor_s: float, lower bound scaling factor (default 0.7)
        num_samples: int, number of new Gaussians to spawn
        
    Returns:
        sampled_depths: list of sampled depth values with added noise
    """
    sampled_depths = []
    lower_bound = scale_factor_s * max_depth_d
    upper_bound = 7.5 * max_depth_d
    
    for _ in range(num_samples):
        # Uniformly sample depth from [s*d, 7.5*d]
        z = np.random.uniform(lower_bound, upper_bound)
        # Add small random noise
        z += np.random.normal(0, 0.01) # Small noise magnitude [G]
        sampled_depths.append(z)
        
    return sampled_depths
```
*Note: The back-projection to 3D coordinates requires pixel coordinates $(u,v)$ which are context-dependent (e.g., derived from the bounding box of a high-loss region or random pixels in sparse areas). The source specifies the depth range and noise but does not detail the pixel selection strategy for guided sampling, implying it targets areas of the image where the sparse cloud is insufficient [G].*

**Edge Cases and Pitfalls:**
*   **Blurring in Sparse Areas:** Guided sampling cannot fully eliminate blurring in areas with no sparse point cloud coverage (e.g., far content outside windows, flames) because accurate depth is unavailable [S1].
*   **Pruning of Correct Gaussians:** Gaussians spawned near the correct location may be pruned during subsequent training if they do not immediately minimize the loss, leading to instability [S1].
*   **Mitigation:** Leveraging depth priors from learning-based depth estimation methods can constrain the spawning range and improve accuracy [S1].

## Subtopics

### [Geometry-Texture-Aware Densification](20660-geometry-texture-aware-densification.md)
Geometry-Texture-Aware Densification (GeoTexDensifier) is a densification strategy for 3D Gaussian Splatting that utilizes geometry priors (monocular depth and normal maps) to guide splitting in weakly textured regions and texture gradients to control densification in fully textured areas, thereby avoiding the over-splitting of floaters in textureless regions.

## Operating characteristics
*   **Strengths:** Alleviates blurring in regions insufficiently covered by the initial sparse point cloud [S1].
*   **Limitations:** Cannot fully eliminate artifacts in challenging scenarios lacking accurate depth (e.g., distant backgrounds, dynamic objects like flames) [S1].
*   **Performance:** Not given in the sources.

## Background
Guided Sampling was introduced in the context of Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis [S1]. It was developed to handle dynamic scenes where the initial sparse point cloud fails to capture the full geometry, particularly in areas with motion or low texture [S1]. The method builds on the standard 3D Gaussian Splatting densification heuristics but adds depth-aware sampling to improve coverage [S1].

## Sources
[S1] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
