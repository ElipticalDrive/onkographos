# Novel View Generation via Viewshed Field

Also called: Inverse Normalizing Flow Sampling, VF Sampling

## Overview
This method generates novel views by treating the generation of high-confidence oriented points as a generative process using Normalizing Flows (NF) [S1]. It samples from a learned latent Gaussian distribution, inverts the mapping to obtain oriented points $(x, d)$ with high Viewshed Field (VF) scores, and reconstructs camera origins to render new perspectives [S1]. It differs from standard NeRF rendering by explicitly sampling the latent space of valid viewing configurations rather than traversing a ray, ensuring generated views are geometrically consistent with the learned VF representation [S1].

## How it works
**Inputs:**
*   A trained Normalizing Flows model $f$ that maps oriented points to a latent space, and its inverse $f^{-1}$ [S1].
*   A trained Viewshed Field (VF) representation [S1].
*   $K$: Number of latent samples to draw [S1].
*   $N$: Number of top-ranked oriented points to select [S1].
*   Threshold: Value applied to the VF to create a 2D mask [S1].

**Outputs:**
*   A rendered image of the novel view [S1].

**Data Structures:**
*   Latent space $Z$: 6-dimensional Gaussian distribution $\mathcal{N}(0, I)$ [S1].
*   Oriented point: Tuple $(x, d)$ where $x \in \mathbb{R}^3$ is the 3D position and $d \in \mathbb{R}^3$ is the unit view direction vector [S1].
*   Camera origin: Vector $o \in \mathbb{R}^3$ [S1].

**Parameters:**
*   $K$: Number of samples drawn from the latent space $Z$. Not given in the sources.
*   $N$: Number of top-ranked oriented points selected based on log probability. Not given in the sources.
*   Threshold: Value applied to the VF to create a 2D mask. Not given in the sources.
*   Architecture: Real-NVP is used for the Normalizing Flows due to the low input dimensionality (6D) [S1].

**Steps:**
1.  **Sample Latent Points:** Draw $K$ independent samples $z_i$ from the 6-dimensional standard Gaussian distribution $Z \sim \mathcal{N}(0, I)$ [S1].
2.  **Inverse Mapping:** For each sample $z_i$, compute the corresponding oriented point $(x_i, d_i)$ using the inverse normalizing flow function:
    $$
    (x_i, d_i) = f^{-1}(z_i)
    $$
    [S1]
3.  **Score and Select:** Calculate the log probability $\log(p_x(x_i))$ for each of the $K$ oriented points using the VF model [S1]. Select the top-$N$ oriented points with the highest log probabilities [S1].
4.  **Reconstruct Camera Origin:** For each selected oriented point $(x, d)$, reconstruct the camera origin $o$ using the following equation:
    $$
    o = x - \text{depth} \cdot d
    $$
    [S1]
    *Note: The specific formula for "depth" is not provided in the sources, only referenced as part of Equation 5 [S1].*
5.  **Render View:** Render the scene from the camera positioned at $o$ facing direction $d$ [S1].
6.  **Masking:** Render the Viewshed Field for the generated view [S1]. Apply a threshold to the VF values to create a 2D viewshed mask [S1]. Sample pixels according to this mask to ensure only high-confidence regions are included in the final output [S1].

**Edge cases and pitfalls:**
*   Direction vectors must be normalized to unit length before origin reconstruction to prevent scaling artifacts [G].
*   The "depth" parameter in Equation 5 is undefined in the sources; incorrect depth values will shift the camera origin incorrectly [S1].
*   High viewshed scores are not guaranteed for all pixels in a rendered view, making the masking step essential [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def generate_novel_view(vf_log_prob, nf_inverse, K, N, threshold, depth_query):
    """
    Generates a novel view by sampling high-score oriented points from the VF latent space.
    
    Args:
        vf_log_prob: Function returning log probability for an oriented point (x, d).
        nf_inverse: The inverse Normalizing Flow function f^-1.
        K: Number of latent samples to draw.
        N: Number of top points to select.
        threshold: Threshold for the 2D viewshed mask.
        depth_query: Function returning depth value for a point and direction.
        
    Returns:
        rendered_views: List of masked novel view images.
    """
    # Step 1: Sample K points from 6D Gaussian latent space Z ~ N(0, I)
    z_samples = [[random.gauss(0, 1) for _ in range(6)] for _ in range(K)]
    
    # Step 2: Inverse mapping to oriented points (x, d)
    oriented_points = []
    for z in z_samples:
        x, d = nf_inverse(z)
        # Normalize direction vector to unit length
        norm = math.sqrt(sum(v * v for v in d))
        d = [v / norm for v in d]
        oriented_points.append((x, d))
        
    # Step 3: Score and Select top-N by log probability
    scores = [vf_log_prob(x, d) for x, d in oriented_points]
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_n_indices = sorted_indices[:N]
    selected_points = [oriented_points[i] for i in top_n_indices]
    
    rendered_views = []
    for x, d in selected_points:
        # Step 4: Reconstruct camera origin o = x - depth * d
        # [G] depth is the distance from x to the surface along d, typically from a depth map or SDF.
        depth_val = depth_query(x, d)
        o = [x[i] - depth_val * d[i] for i in range(3)]
        
        # Step 5: Render view from origin o facing direction d
        # [G] Standard volume rendering or rasterization along rays from o with direction d is performed here.
        image = [] 
        
        # Step 6: Apply viewshed mask
        # [G] Standard evaluation of VF along rays for the current camera pose is performed here.
        vf_map = []
        mask = [1.0 if v > threshold else 0.0 for v in vf_map]
        masked_image = [image[i] * mask[i] for i in range(len(image))]
        
        rendered_views.append(masked_image)
        
    return rendered_views
```

## Subtopics

### Novel View Generation via Normalizing Flows
A specific application of the method where the Normalizing Flows architecture (specifically Real-NVP) is used to map high-value VF points to a Gaussian distribution [S1]. It is chosen for its efficiency with low-dimensional inputs (6D) [S1]. The process involves sampling from the 6D Gaussian, recovering the oriented point $(\tilde{x}, \tilde{d})$ via inverse mapping, and reconstructing the camera origin using Equation 5 ($o = \tilde{x} - \text{depth} \cdot \tilde{d}$) [S1]. It is used to initialize registration processes and generate novel views [S1].

### [Directed Distance Fields (DDF)](9276-directed-distance-fields-ddf.md)
A Directed Distance Field (DDF) is a 5D neural field representation that maps a 3D position $p$ and a view direction $v$ to a binary visibility $\xi(p, v)$ and a non-negative distance $d(p, v)$ to the first surface intersection along the ray defined by $(p, v)$. It solves the problem of efficient, differentiable geometric rendering by enabling depth map computation with a single forward pass per pixel, unlike standard implicit shapes which require multiple queries or complex calculations. It differs from Signed Directional Distance Fields by lacking a sign; a DDF measures the distance to the next object after an intersection, reducing complexity but potentially limiting representational utility for certain internal structures.

## Operating characteristics
*   **Time Complexity:** Proportional to $K$ and the dimensionality of the input (6D) [S1].
*   **Strengths:** Enables generation of novel views from high-probability oriented points without iterative root-finding or extensive sampling required by standard implicit shapes [S1]. Useful for initializing registration processes by generating 3D point clouds [S1].
*   **Limitations:** Requires a trained Normalizing Flows model alongside the VF [S1]. The specific depth reconstruction formula (Equation 5) relies on an undefined "depth" parameter in the provided text [S1]. High viewshed score is not guaranteed for all pixels in the rendered view, necessitating masking [S1].
*   **When to use:** When generating novel views that are geometrically consistent with the VF representation, or for initializing rigid registration between scenes using VF-generated point clouds [S1].

## Background
The method originates from "VF-NeRF: Viewshed Fields for Rigid NeRF Registration" [S1]. It addresses the challenge that VF is an implicit function and does not directly provide oriented points for virtual camera placement [S1]. By treating the problem as a generative process using Normalizing Flows (NF) [S1], the method maps high-value VF points to a Gaussian distribution in latent space during NeRF training [S1]. This allows for the sampling of high-value VF points to direct virtual cameras, aiding in novel view synthesis and registration initialization [S1]. The approach builds on prior work in NeRF registration such as DRegNeRF and BARF, but uses VF and NF for explicit geometric guidance [S1].

## Sources
[S1] VF-NeRF: Viewshed Fields for Rigid NeRF Registration, https://doi.org/10.1007/978-3-031-73027-6_10, fetched 2026-10-26
