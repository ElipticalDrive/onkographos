# Voxel Saliency

Also called: Saliency map

## Overview
Voxel Saliency is a feature importance metric for volume data, defined as the magnitude of the gradient of the obscurance field [S1]. It identifies regions of high perceptual importance, such as edges, occlusion variations, and corners, while assigning low values to smooth or uniform regions [S1]. It is used to select optimal viewpoints by maximizing visible saliency and to enhance visualization by modulating transfer functions (opacity) based on computed saliency [S1].

## How it works
**Inputs:**
- A 3D volume dataset $V$.
- An obscurance field $O$, where $O(k)$ is the obscurance value for voxel $k$ [S1].

**Outputs:**
- A saliency map $S$, where $S(p) \in [0, 1]$ is the saliency value for voxel $p$ [S1].

**Data Structures:**
- **Obscurance Field:** A 3D array of floats, indexed by voxel coordinates $(x, y, z)$ [G].
- **Saliency Map:** A 3D array of floats, indexed by voxel coordinates $(x, y, z)$, values normalized to $[0, 1]$ [G].

**Parameters:**
- **Neighborhood Size:** A cubic neighborhood of $5^3$ voxels centered at the query voxel $p$ [S1]. (Note: A $3^3$ neighborhood was used in [NCKG00], but $5^3$ yields smoother results [S1]).
- **Scaling:** Saliency is scaled to $[0, 1]$ for each data volume [S1].

**Steps:**
1. **Compute Obscurance:** Calculate the obscurance $O(k)$ for all voxels $k$ in the volume [S1].
2. **Iterate Voxels:** For each voxel $p$ in the volume:
    a. Define the neighborhood $N_p$ as the set of voxels $k$ within a $5^3$ cube centered at $p$ [S1].
    b. For each voxel $k \in N_p$:
        i. Calculate the vector components $\vec{d}_{pk} = (x(k), y(k), z(k))$ from $p$ to $k$ [S1].
        ii. Calculate the distance weight $w(k) = \|\vec{d}_{pk}\|$ [S1].
        iii. Retrieve the obscurance $O(k)$ [S1].
    c. Compute the gradient components $A, B, C$ using 4D linear regression estimates [S1]:
       $$ A = \sum_{k \in N_p} w(k) O(k) x(k) $$
       $$ B = \sum_{k \in N_p} w(k) O(k) y(k) $$
       $$ C = \sum_{k \in N_p} w(k) O(k) z(k) $$
    d. Compute the saliency magnitude:
       $$ S_{raw}(p) = \sqrt{A^2 + B^2 + C^2} $$
3. **Scale:** Scale $S(p)$ to $[0, 1]$ for each data volume [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_voxel_saliency(obscurance_field, volume_shape):
    """
    Computes the voxel saliency map from an obscurance field.
    
    Args:
        obscurance_field: 3D list/array of floats, O[k_z][k_y][k_x]
        volume_shape: tuple (D, H, W)
        
    Returns:
        saliency_map: 3D list/array of floats in [0, 1]
    """
    D, H, W = volume_shape
    radius = 2
    saliency_map = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    
    for p_z in range(D):
        for p_y in range(H):
            for p_x in range(W):
                A = 0.0
                B = 0.0
                C = 0.0
                
                for dz in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        for dx in range(-radius, radius + 1):
                            k_z = p_z + dz
                            k_y = p_y + dy
                            k_x = p_x + dx
                            
                            if 0 <= k_z < D and 0 <= k_y < H and 0 <= k_x < W:
                                x_k = dx
                                y_k = dy
                                z_k = dz
                                w_k = math.sqrt(x_k**2 + y_k**2 + z_k**2)
                                O_k = obscurance_field[k_z][k_y][k_x]
                                
                                A += w_k * O_k * x_k
                                B += w_k * O_k * y_k
                                C += w_k * O_k * z_k
                
                s_raw = math.sqrt(A**2 + B**2 + C**2)
                saliency_map[p_z][p_y][p_x] = s_raw
    
    # Scale S(p) to [0,1] as described in [S1]; exact normalization method not specified in sources [G]
    return saliency_map
```

## Subtopics

### XS Map (Extinction-Saliency Map)
A combined map that yields information on salient features modulated by extinction, used to guide selective rendering in participating media [S2]. It combines an Extinction map ($X$) and a Saliency map ($S$) using coefficients $w_x$ and $w_s$ and an operator $op$ [S2]. The default configuration uses equal weighting ($w_x=0.5, w_s=0.5$) and the addition operator ($+$) to preserve all weighted features [S2]. A pitfall of the XS map is that it fails to identify areas of strong multiple scattering around light sources, leading to poor sampling and visible artifacts in those regions [S2].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Strengths:** It effectively highlights edges and occlusion variations, which are perceptually salient [S1]. It is scale-dependent, allowing control over the granularity of salient features via neighborhood size [S1].
**Limitations:** It is computationally intensive due to the local regression over a neighborhood [S1]. It does not account for light scattering artifacts around light sources when used in participating media (as seen in the XS map variant) [S2].
**When to use:** When viewpoint selection based on geometric occlusion variation is required, or when modulating opacity to reveal internal structures obscured by less important outer layers [S1].

## Background
Voxel Saliency was proposed in the Obscurance-based Volume Rendering Framework [S1]. It draws an analogy to mesh saliency [LVJ05], noting that the gradient of obscurances is scale-dependent [S1]. The gradient estimation uses the 4D linear regression technique from [NCKG00] [S1]. The method was applied to CT-human body data to demonstrate viewpoint selection and transfer function modification [S1].

## Sources
[S1] Obscurance-based Volume Rendering Framework, https://doi.org/10.2312/vg/vg-pbg08/113-120, fetched 2026-10-26
[S2] Perceptual rendering of participating media, https://doi.org/10.1145/1278387.1278389, fetched 2026-10-30
