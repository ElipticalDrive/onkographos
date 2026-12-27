# Convex Combination Color Decoder

Also called: Color Decoder

## Overview
The Convex Combination Color Decoder is a specific neural network architecture for predicting view-dependent color in differentiable volume rendering, designed to disentangle diffuse appearance from glossy reflections [S1]. It solves the problem of modeling complex lighting interactions, such as specular highlights and environment reflections, which standard NeRF color decoders often fail to capture accurately [S1]. It sets itself apart from its siblings by explicitly computing a convex combination of a view-dependent diffuse component and a reflection component, weighted by a geometry-derived coefficient, rather than relying on a single monolithic MLP to predict color from viewing direction [S1].

## How it works
**Inputs and Outputs:**
*   3D position $\mathbf{x}^{(i)}$ of the sample point along the ray [S1].
*   Viewing direction $\mathbf{d}$ (camera ray direction) [S1].
*   Reflected direction $\mathbf{d}'$ (reflection of $\mathbf{d}$ about the surface normal) [S1].
*   Intermediate features from the geometry encoder: bottleneck vector $\mathbf{b}^{(i)}$ and surface normal $\mathbf{n}^{(i)}$ [S1].
*   Dot product $\mathbf{d} \cdot \mathbf{n}^{(i)}$ [S1].
*   Reflection feature $\bar{\mathbf{f}}$ (computed from the geometry encoder, fed at every sample point) [S1].
*   Predicted color $\mathbf{c}(\mathbf{x}^{(i)}, \mathbf{d}) \in \mathbb{R}^3$ [S1].

**Data Structures:**
*   $\mathbf{b}^{(i)}$: Bottleneck feature vector, output by a small MLP applied to geometry features [S1].
*   $\mathbf{n}^{(i)}$: Surface normal vector, output by the geometry encoder [S1].
*   $\bar{\mathbf{f}}$: Reflection feature vector, output by the geometry encoder [S1].
*   $\beta^{(i)}$: Weighting coefficient, output by the geometry encoder followed by a sigmoid nonlinearity $\sigma(\cdot)$ [S1].

**Steps:**
1.  **Compute Weighting Coefficient:** Calculate $\beta^{(i)}$ using the geometry encoder's output features, passed through a sigmoid function:
    $$ \beta^{(i)} = \sigma(\text{GeometryEncoder}(\dots)) $$
    where $\beta^{(i)} \in [0, 1]$ [S1].
2.  **Compute View-Dependent Color Component ($\mathbf{c}_v$):** Pass the position $\mathbf{x}^{(i)}$, bottleneck $\mathbf{b}^{(i)}$, normal $\mathbf{n}^{(i)}$, and viewing direction $\mathbf{d}$ into MLP $g$:
    $$ \mathbf{c}_v(\mathbf{x}^{(i)}, \mathbf{d}) = g(\mathbf{x}^{(i)}, \mathbf{b}^{(i)}, \mathbf{n}^{(i)}, \mathbf{d}) $$
    This component models typical view-dependent appearance [S1].
3.  **Compute Reflection Color Component ($\mathbf{c}_r$):** Pass the position $\mathbf{x}^{(i)}$, bottleneck $\mathbf{b}^{(i)}$, normal $\mathbf{n}^{(i)}$, dot product $\mathbf{d} \cdot \mathbf{n}^{(i)}$, reflected direction $\mathbf{d}'$, and reflection feature $\bar{\mathbf{f}}$ into MLP $h$:
    $$ \mathbf{c}_r(\mathbf{x}^{(i)}, \mathbf{d}') = h(\mathbf{x}^{(i)}, \mathbf{b}^{(i)}, \mathbf{n}^{(i)}, \mathbf{d} \cdot \mathbf{n}^{(i)}, \mathbf{d}', \bar{\mathbf{f}}) $$
    This component is designed to model glossy appearance and reflections [S1].
4.  **Combine Components:** Compute the final color as a convex combination:
    $$ \mathbf{c}(\mathbf{x}^{(i)}, \mathbf{d}) = \beta^{(i)} \mathbf{c}_v(\mathbf{x}^{(i)}, \mathbf{d}) + (1 - \beta^{(i)}) \mathbf{c}_r(\mathbf{x}^{(i)}, \mathbf{d}') $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concat_last_dim(*tensors):
    """Concatenate input tensors along the final axis."""
    # Standard operation: joins tensors along the last dimension
    return ConcatLastDim(*tensors)

def dot_product(a, b):
    """Compute element-wise product and sum along the last dimension."""
    # Standard operation: sum(a * b, axis=-1)
    return Sum(a * b, axis=-1)

def convex_combination_color_decoder(
    x: Tensor,          # Position (3,)
    d: Tensor,          # Viewing direction (3,)
    b: Tensor,          # Bottleneck feature (F_b,)
    n: Tensor,          # Normal (3,)
    d_reflected: Tensor,# Reflected direction (3,)
    f_bar: Tensor,      # Reflection feature (F_f,)
    beta: Tensor,       # Weighting coefficient (1,)
    mlp_g: Module,      # MLP for view-dependent color
    mlp_h: Module       # MLP for reflection color
) -> Tensor:
    """
    Computes the final color using a convex combination of view-dependent
    and reflection components.
    
    Args:
        x: 3D position of the sample point.
        d: Camera ray viewing direction.
        b: Bottleneck feature vector from geometry encoder.
        n: Surface normal vector.
        d_reflected: Reflection of d about n.
        f_bar: Reflection feature from geometry encoder.
        beta: Weighting coefficient from geometry encoder (sigmoid output).
        mlp_g: MLP g predicting view-dependent color.
        mlp_h: MLP h predicting reflection color.
        
    Returns:
        Predicted color (3,).
    """
    # Step 2: Compute view-dependent color component c_v
    # Inputs: x, b, n, d
    c_v = mlp_g(concat_last_dim(x, b, n, d))
    
    # Step 3: Compute reflection color component c_r
    # Inputs: x, b, n, d.n, d_reflected, f_bar
    d_dot_n = dot_product(d, n)
    c_r = mlp_h(concat_last_dim(x, b, n, d_dot_n, d_reflected, f_bar))
    
    # Step 4: Combine components
    # c = beta * c_v + (1 - beta) * c_r
    c = beta * c_v + (1 - beta) * c_r
    
    return c
```

**Parameters:**
*   MLP $g$ and $h$: Small MLPs. Specific dimensions and layer counts are not given in the primary text but are referenced in the supplement of [S1].
*   $\beta^{(i)}$: Output by geometry encoder + sigmoid.

**Edge Cases and Pitfalls:**
*   **Fuzzy Geometry:** Early in optimization, geometry is fuzzy. Feeding $\bar{\mathbf{f}}$ into the color decoder at every sample point (rather than just in image space) aids convergence [S1].
*   **Distant Reflections:** Properly downweighting distant content is crucial to prevent aliasing in reflections of distant illumination [S1].

## Subtopics

### Disentangled Appearance Modeling
A technique to handle inconsistent lighting, transient objects, or weather variations by disentangling scene content from appearance factors, enabling robust reconstruction from unstructured image collections [S2, unofficial]. It introduces learnable per-image latent appearance codes as input to the network alongside samples to explain per-view variability [S2, unofficial]. This allows the core geometry to be reconstructed while residual factors are absorbed by the appearance codes, enabling rendering with varying lighting or weather [S2, unofficial]. Introduced in NeRF-in-the-wild, with extensions including GRAF, HaNeRF, and RawNeRF [S2, unofficial].

## Operating characteristics
*   **Complexity:** Adds computational overhead compared to a single-color MLP due to the two separate MLPs ($g$ and $h$) and the computation of the reflection direction and dot product [S1].
*   **Strengths:** Better modeling of glossy appearance and reflections compared to standard NeRF color decoders [S1]. Improved convergence when geometry is fuzzy by using reflection features at every sample point [S1].
*   **Limitations:** Requires accurate surface normals and reflection features from the geometry encoder [S1]. Sensitive to aliasing in distant reflections if not properly downweighted [S1].
*   **When to use:** When the scene contains significant glossy or reflective surfaces and standard NeRF color decoders fail to capture view-dependent specularities [S1].

## Background
The Convex Combination Color Decoder was introduced in NeRF-Casting [S1]. It is inspired by UniSDF [S1] but differs by applying the weighting $\beta$ in 3D space rather than image space and feeding reflected features $\bar{\mathbf{f}}$ at every sample point [S1]. The geometry representation is based on Zip-NeRF [S1].

## Sources
[S1] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S2] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
