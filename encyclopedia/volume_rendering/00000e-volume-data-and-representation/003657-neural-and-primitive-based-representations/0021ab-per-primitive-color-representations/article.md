# Per-Primitive Color Representations
## Overview
Per-Primitive Color Representations define view-dependent color functions $f(\mathbf{d})$ that map a viewing direction $\mathbf{d}$ to an RGB color vector $\mathbf{c}$ for each individual primitive in a scene [S1, unofficial]. They differ from sibling methods by storing directional coefficients directly on the primitive rather than computing them via a global neural network lookup [G].
## Shared principles
All methods in this family encode view-dependent color per primitive using mathematical functions evaluated at the viewing direction $\mathbf{d}$ [S1, unofficial]. The output is computed as a weighted sum of learnable color vectors, where weights depend on the viewing direction and basis geometry [G]. The primitives are trained by minimizing the difference between rendered observations and ground truth images [G]. Memory cost is proportional to the number of basis sites or lobes per primitive, which is typically small compared to spatial attributes [S1, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_sv(d, sites, colors, temps):
    # d: (3,) viewing direction, assumed unit length [G]
    # sites: (K, 3) array of unit vectors s_k 
    # colors: (K, 3) array of RGB vectors c_k 
    # temps: (K,) array of temperatures tau_k > 0 
    K = len(sites)
    total_weight = 0.0
    exp_vals = [0.0] * K
    for k in range(K):
        dot = sum(sites[k][i] * d[i] for i in range(3))
        exp_val = math.exp(temps[k] * dot)
        exp_vals[k] = exp_val
        total_weight += exp_val
    # Numerical stability: subtract max(exp_vals) before division when temps are large [G]
    color = [0.0, 0.0, 0.0]
    for k in range(K):
        w_k = exp_vals[k] / total_weight
        for i in range(3):
            color[i] += w_k * colors[k][i]
    return color
```
## Subtopics

### [Soft Spherical Voronoi View-Dependent Color](2914-soft-spherical-voronoi-view-dependent-color.md)
Uses a softmax-weighted partition of the sphere into $K$ learnable sites to model color. It differs from Spherical Gaussians by ensuring well-defined gradients for all sites and avoiding competition between overlapping kernels. Choose when high-fidelity specular highlights are needed with stable gradients.
| Method | Sites/Lobes | Parameters | PSNR (bonsai) | LPIPS |
|---|---|---|---|---|
| SH | Degree 3 | 48 | 31.57 | +0.003 |
| SB | 2 | 15 | 31.97 | +0.003 |
| SV | 7 | 49 | 32.62 | Best |

## Background
Introduced in the context of spatial texture-atlas splatting [S1, unofficial]. The methods were evaluated during teacher training and atlas finetune phases [S1, unofficial]. SV achieved 32.62 PSNR (full atlas) compared to SH's 31.57 and SB's 31.97, with the best LPIPS by 0.003 [S1, unofficial]. At typical primitive counts, the atlas memory dominates, making the parameter saving of SB less critical than the quality gain of SV [S1, unofficial].
## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
