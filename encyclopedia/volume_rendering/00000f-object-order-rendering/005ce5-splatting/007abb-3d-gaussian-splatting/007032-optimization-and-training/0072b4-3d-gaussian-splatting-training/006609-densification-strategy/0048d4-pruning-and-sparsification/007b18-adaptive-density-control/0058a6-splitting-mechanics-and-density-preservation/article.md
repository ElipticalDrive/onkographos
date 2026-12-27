# Splitting Mechanics and Density Preservation
## Overview
Splitting Mechanics and Density Preservation is a family of densification strategies for 3D Gaussian Splatting that modifies child parameters to ensure the sum of their densities approximates the parent's density, thereby preventing loss function perturbations and Gaussian clustering . Unlike standard 3DGS splitting which may cause instability, this approach discards cloning operations entirely and relies solely on splitting with learned opacity and size adaptations .
## Shared principles
The family shares a core mechanism where a parent Gaussian is replaced by two children along its principal axis, with parameters adapted to preserve local density .
1. **Axis Selection:** Identify the principal axis with the largest scale value $\sigma_{max}$ of the parent Gaussian [Parent].
2. **Mean Shift:** Calculate the shift distance $\Delta = \alpha \cdot \sigma_{max}$ . Create two new means $\mu_{c1}$ and $\mu_{c2}$ by shifting the parent mean $\mu_{p}$ along the selected axis by $+\Delta$ and $-\Delta$ respectively .
3. **Parameter Adaptation:** Compute the child scale $\sigma_{c}$ and opacity $o_{c}$ using a learned offline function:
$$(\sigma_{c}, o_{c}) = \text{SplitAdaptation}(\sigma_{p}, o_{p})$$
This function ensures the resulting density of the sum of the two children is close to the density of the mother Gaussian .
4. **Inheritance:** Copy the parent's rotation $R_{p}$ and spherical harmonic coefficients $C_{p}$ to both children [Parent].
5. **Cloning Discard:** Do not perform cloning operations; rely exclusively on splitting for densification .

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def density_preserving_split(parent_gaussian, alpha=0.3):
    # 1. Axis Selection
    max_scale_idx = max(range(len(parent_gaussian.scale)), key=lambda i: parent_gaussian.scale[i])
    sigma_max = parent_gaussian.scale[max_scale_idx]
    v_axis_local = [0.0, 0.0, 0.0]
    v_axis_local[max_scale_idx] = 1.0
    
    # 2. Mean Shift
    delta = alpha * sigma_max
    mu_local_c1 = [parent_gaussian.mean[i] + delta * v_axis_local[i] for i in range(3)]
    mu_local_c2 = [parent_gaussian.mean[i] - delta * v_axis_local[i] for i in range(3)]
    
    # Transform to world space
    mu_world_c1 = rotate(parent_gaussian.rotation, mu_local_c1)
    mu_world_c2 = rotate(parent_gaussian.rotation, mu_local_c2)
    
    # 3. Parameter Adaptation
    # SplitAdaptation implementation not provided in sources; applies learned scale/opacity adjustments .
    sigma_c, o_c = SplitAdaptation(parent_gaussian.scale, parent_gaussian.opacity)
    
    # 4. Inheritance
    rotation_c = parent_gaussian.rotation
    sh_coeffs_c = parent_gaussian.sh_coeffs
    
    # 5. Construct Children
    child1 = Gaussian(mean=mu_world_c1, scale=sigma_c, opacity=o_c, rotation=rotation_c, sh_coeffs=sh_coeffs_c)
    child2 = Gaussian(mean=mu_world_c2, scale=sigma_c, opacity=o_c, rotation=rotation_c, sh_coeffs=sh_coeffs_c)
    
    return child1, child2
```
## Subtopics

### [Density-preserving Gaussian splitting](9290-density-preserving-gaussian-splitting.md)
A specific implementation that uses a fixed splitting constant $\alpha = 0.3$ [9290-density-preserving-gaussian-splitting.md]. It explicitly accounts for opacity variations during adaptation to prevent clusters of Gaussians [9290-density-preserving-gaussian-splitting.md]. Choose this when stability and density preservation are prioritized over the complexity of cloning-based methods [9290-density-preserving-gaussian-splitting.md]. See [Density-preserving Gaussian splitting](9290-density-preserving-gaussian-splitting.md).

## Background
Not given in the sources.

