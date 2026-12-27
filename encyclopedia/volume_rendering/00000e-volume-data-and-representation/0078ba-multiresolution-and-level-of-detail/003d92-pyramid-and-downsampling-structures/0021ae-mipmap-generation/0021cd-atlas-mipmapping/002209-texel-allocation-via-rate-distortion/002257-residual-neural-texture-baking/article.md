# Residual Neural Texture Baking
Also called: Hash Grid Residual Baking, Residual Baking
## Overview
Residual Neural Texture Baking is a post-training stage that converts a learned neural appearance model into a static spatial texture atlas, thereby eliminating neural network inference costs during rendering [S1, unofficial]. It differs from its parent [Texel Allocation via Rate-Distortion](2672-texel-allocation-via-rate-distortion.md) by computing the anisotropic texel resolution per surfel via Nyquist matching and performing the network evaluation to bake the residual into a fixed-width atlas [S1, unofficial].
## How it works
**Inputs and outputs:**
- Input: The trained hash grid features $\mathbf{E}_\theta$ and MLP decoder weights $f_\phi$; the set of surfels $\mathcal{G}$ with their spatial positions, tangent bases $\{\mathbf{u}, \mathbf{v}\}$, and scales $\{s_{g,u}, s_{g,v}\}$; the finest hash voxel size $\delta$; the UV half-extent factor $e$; and atlas bounds $r_{\min}, r_{\max}$ [S1, unofficial].
- Output: An RGB texture atlas containing the baked residual colors for all surfels [S1, unofficial].

**Data structures:**
- **Hash Grid:** A multiresolution hash grid with four levels [S1, unofficial]. Each level stores 4-D feature vectors [S1, unofficial]. The base resolution depends on the scene's spatial extent [S1, unofficial].
- **MLP Decoder:** A network $f_\phi$ with two hidden layers, each of width 16 [S1, unofficial].
- **Surfel Attributes:** For each surfel $g$, the tangent axes $\mathbf{u}, \mathbf{v}$ and scales $s_{g,u}, s_{g,v}$ are required to compute anisotropic resolutions [S1, unofficial].

**Method steps:**
1. **Evaluate Residual:** For every surfel $g$, evaluate the hash grid $\mathbf{E}_\theta(\mathbf{x})$ over the spatial domain that will map to its texture region [S1, unofficial]. This involves trilinearly interpolating the features of every hash level, concatenating them, and decoding the result with the MLP $f_\phi$ to obtain the spatial residual $f_\phi(\mathbf{E}_\theta(\mathbf{x}))$ [S1, unofficial].
2. **Compute Fragment Color:** Calculate the final color using the residual formula:
   $$ \mathbf{c}(\mathbf{x}, \mathbf{d}) = \text{ReLU}\left(\text{ReLU}(f_{SV}(\mathbf{d}) + b_{SV}) + f_\phi(\mathbf{E}_\theta(\mathbf{x}))\right) $$
   where $f_{SV}(\mathbf{d})$ is the view-dependent color, $b_{SV}=0.5$ is a neutral gray baseline, and $f_\phi(\mathbf{E}_\theta(\mathbf{x}))$ is the spatial residual [S1, unofficial]. During baking, the view-dependent term is fixed or pre-computed, and the spatial residual is baked into the texture [S1, unofficial].
3. **Determine Anisotropic Resolution:** For each surfel $g$ and tangent axis $a \in \{u, v\}$, calculate the required texel resolution $r_{g,a}$ to match the Nyquist rate of the finest hash voxel $\delta$ [S1, unofficial]:
   $$ r_{g,a} = \text{clamp} \left( 2^{\lceil \log_2(4es_{g,a}/\delta) \rceil}, r_{\min}, r_{\max} \right) $$
   where $s_{g,a}$ is the surfel scale on axis $a$, $e$ is the UV half-extent in units of that scale, and the factor 4 combines the $2e$ span with Nyquist sampling [S1, unofficial]. Typical values are $r_{\min} = 4$ and $r_{\max} = 64$ [S1, unofficial].
4. **Pack Atlas:** Pack the anisotropic rectangular regions for each surfel into a fixed-width texture atlas using a shelf-packing algorithm [S1, unofficial].

**Parameters:**
- Hash grid levels: 4 [S1, unofficial].
- Feature dimension: 4-D [S1, unofficial].
- MLP hidden layers: 2 [S1, unofficial].
- MLP hidden width: 16 [S1, unofficial].
- Baseline offset $b_{SV}$: 0.5 [S1, unofficial].
- Resolution bounds: $r_{\min}=4, r_{\max}=64$ [S1, unofficial].

**Edge cases and pitfalls:**
- The residual is unbounded, allowing the texture to subtract from the base color [S1, unofficial]. This capability allows a single surfel to carry detail that a positive-only texture would require splitting to reproduce [S1, unofficial].
- The hash grid is queried at every fragment along the surfel's surface, allowing it to absorb fine spatial texture, while per-surfel attributes (which are constant across a surfel) absorb low-frequency view dependence [S1, unofficial].
- Anisotropic rectangles are used to avoid square padding on thin surfels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bake_residual_atlas(surfels, hash_grid, mlp, delta, e, r_min=4, r_max=64):
    atlas = []
    for surfel in surfels:
        # Compute anisotropic resolution per axis
        resolutions = []
        for axis in ['u', 'v']:
            scale = surfel.scales[axis]
            # Clamp to bounds, power-of-two step
            raw = 2 ** math.ceil(math.log2(4 * e * scale / delta))
            res = max(r_min, min(r_max, raw))
            resolutions.append(res)
        
        # Evaluate hash grid over the surfel's spatial domain
        residual_map = []
        for x in surfel.spatial_samples(resolutions):
            features = []
            for level in hash_grid.levels:
                feat = level.query_trilinear(x)
                features.append(feat)
            concat_feat = concatenate(features)
            residual = mlp.decode(concat_feat)
            residual_map.append(residual)
        
        # Store in atlas with computed dimensions
        atlas.append({
            'resolution': resolutions,
            'data': residual_map
        })
    return pack_atlas_shelf(atlas)
```

## Subtopics

### [Neural Model Training for Atlas Baking](3308-neural-model-training-for-atlas-baking.md)
Defines the training configuration for the underlying hash-grid and MLP model used to generate the residual field. It provides the specific hyperparameters and optimization schedule required before the baking step occurs, distinguishing itself by focusing on the learning phase rather than the spatial evaluation and atlas packing. See [Neural Model Training for Atlas Baking](3308-neural-model-training-for-atlas-baking.md).

## Operating characteristics
- **Time Complexity:** Baking is an offline step whose cost scales linearly with the total number of texels in the atlas, which is determined by the number of surfels and their anisotropic resolutions [S1, unofficial].
- **Memory Complexity:** Memory usage is dominated by the fixed-width RGB atlas size, proportional to the sum of $r_{g,u} \times r_{g,v}$ across all surfels [S1, unofficial].
- **Performance:** Eliminates neural network inference during rendering, enabling ultrafast spatial texture-atlas splatting [S1, unofficial].
- **Strengths:** High-fidelity view-dependent appearance; efficient rendering after baking; unbounded residuals allow for compact representation of complex details [S1, unofficial].
- **Limitations:** Requires a training phase before baking; atlas packing can be complex for highly anisotropic surfels [S1, unofficial].

## Background
Residual Neural Texture Baking is introduced in "Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting" [S1, unofficial]. It builds on the concept of using neural radiance fields or hash grids for appearance representation and adapts it for real-time splatting by baking the learned features into a static texture [S1, unofficial]. The method leverages the fact that spatial variations are high-frequency and can be captured by the hash grid, while view dependence is low-frequency and can be handled by per-surfel attributes or a simple view-dependent function [S1, unofficial].

## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
