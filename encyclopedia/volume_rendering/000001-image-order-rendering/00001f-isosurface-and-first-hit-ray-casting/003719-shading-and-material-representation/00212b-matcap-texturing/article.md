# Matcap Texturing

Also called: MatCap Shading, Material Capture Shading

## Overview
Matcap Texturing is a shading technique that maps surface normals and view directions to a pre-rendered material capture image (matcap) to simulate complex lighting and material appearances without real-time light calculations [S1, unofficial][S2, unofficial]. It differs from [Deferred Shading for Isosurfaces](867-deferred-shading-for-isosurfaces.md) by baking lighting into the texture lookup rather than computing it in a deferred pass, and from [Isosurface Color Enhancement](7670-isosurface-color-enhancement.md) by relying on environmental reflection maps rather than local density gradients [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
*   Intersection point $\mathbf{p}$ (from parent [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md)) [G].
*   Surface normal $\mathbf{n}$ at $\mathbf{p}$, normalized [S2, unofficial].
*   Ray direction $\mathbf{d}$ from camera to $\mathbf{p}$, normalized [S2, unofficial].
*   Matcap texture $T$ of size $W \times H$ (width $\times$ height), containing RGBA or RGBK data [S2, unofficial].
*   Optional parameters `shading_color_func` or `shading_color_tuple` for base color modulation [S2, unofficial].

**Outputs:**
*   Final pixel color $C_{final}$.

**Data Structures:**
*   Matcap Texture: 2D array of floats (normalized 0-1) or integers (0-255) [S2, unofficial]. Layout: $T[y, x]$ where $y \in [0, H-1]$ and $x \in [0, W-1]$ [G].

**Steps:**

1.  **Handle Miss:** If the ray does not intersect the isosurface, return white $(1.0, 1.0, 1.0)$ [S1, unofficial].
2.  **Compute View Basis:** Define a world up vector $\mathbf{u}_{world} = (0, 1, 0)$ [S2, unofficial]. Compute the orthogonal basis for the view space relative to the ray direction $\mathbf{d}$:
    $$ \mathbf{v}_{up} = \frac{\mathbf{u}_{world} - (\mathbf{u}_{world} \cdot \mathbf{d})\mathbf{d}}{\|\mathbf{u}_{world} - (\mathbf{u}_{world} \cdot \mathbf{d})\mathbf{d}\|} $$
    $$ \mathbf{v}_{left} = \mathbf{d} \times \mathbf{v}_{up} $$
    [S2, unofficial]
3.  **Project Normal:** Compute the 2D coordinates $(u, v)$ on the matcap texture by projecting the surface normal $\mathbf{n}$ onto the view basis:
    $$ u = -\mathbf{n} \cdot \mathbf{v}_{left} $$
    $$ v = \mathbf{n} \cdot \mathbf{v}_{up} $$
    [S2, unofficial]
    *Alternative Method (Reflection-based):* Some implementations use the reflection vector instead of the normal projection [S1, unofficial]. Compute the view vector in camera space: $\mathbf{d}_{sc} = (d_x, d_y, -d_z)$ [S1, unofficial]. Compute the reflection vector $\mathbf{r}$ of $\mathbf{d}_{sc}$ against $\mathbf{n}$:
    $$ \mathbf{r} = \mathbf{d}_{sc} - 2(\mathbf{n} \cdot \mathbf{d}_{sc})\mathbf{n} $$
    [S1, unofficial]. Compute magnitude $m = 2\|\mathbf{r}\|$ [S1, unofficial]. Compute UVs:
    $$ u = \frac{r_x}{m} + 0.5 $$
    $$ v = \frac{r_y}{m} + 0.5 $$
    [S1, unofficial]. Invert UVs: $u = 1 - u$, $v = 1 - v$ [S1, unofficial]. Clamp $u, v$ to $[0, 1]$ [S1, unofficial].
4.  **Sample Texture:** Convert normalized coordinates $(u, v)$ to pixel indices $(x, y)$:
    $$ x = \lfloor u \cdot W \rfloor $$
    $$ y = \lfloor v \cdot H \rfloor $$
    [S1, unofficial]. Clamp $x$ to $[0, W-1]$ and $y$ to $[0, H-1]$ [S1, unofficial]. Sample the texture $T$ at $(x, y)$ using bilinear interpolation or nearest neighbor [S2, unofficial]. Let the sampled color be $C_{matcap} = (R, G, B)$ [S2, unofficial].
5.  **Modulate Color:** If `shading_color_func` is provided, compute base color $C_{base}$ from $\mathbf{p}$ [S2, unofficial]. Otherwise, use `shading_color_tuple` [S2, unofficial]. Decompose $C_{base}$ into $c_r, c_g, c_b$ [S2, unofficial]. Compute $c_k = 1.0 - (c_r + c_b + c_g)$ [S2, unofficial]. Compute final color:
    $$ C_{final} = c_r R + c_b B + c_g G + c_k K $$
    [S2, unofficial]. If no modulation is used, $C_{final} = C_{matcap}$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def matcap_shading(normal, ray_dir, matcap_texture, shading_color_func=None, shading_color_tuple=None):
    """
    normal: (3,) array, normalized surface normal
    ray_dir: (3,) array, normalized ray direction from camera to hit point
    matcap_texture: (H, W, 4) array, RGBA matcap image
    shading_color_func: optional function(p) -> (3,) base color
    shading_color_tuple: optional tuple of (R, G, B) for constant base color
    """
    # 1. Handle Miss (Assumed handled by caller, but for completeness)
    # If no hit, return (1.0, 1.0, 1.0)
    
    # 2. Compute View Basis
    up_world = np.array([0.0, 1.0, 0.0])
    
    # Project up_world onto plane orthogonal to ray_dir
    proj_up = up_world - np.dot(up_world, ray_dir) * ray_dir
    norm_proj_up = np.linalg.norm(proj_up)
    
    if norm_proj_up < 1e-6:
        # Ray is parallel to up_world, use arbitrary orthogonal vector
        v_up = np.array([1.0, 0.0, 0.0])
    else:
        v_up = proj_up / norm_proj_up
        
    v_left = np.cross(ray_dir, v_up)
    
    # 3. Project Normal to Basis (Method from S2)
    u = -np.dot(normal, v_left)
    v = np.dot(normal, v_up)
    
    # 4. Sample Texture
    H, W, _ = matcap_texture.shape
    
    # Convert to pixel coordinates
    x = int(round((u + 1.0) / 2.0 * W))
    y = int(round((-v + 1.0) / 2.0 * H))
    
    # Clamp to boundaries
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    
    # Sample using nearest neighbor (order 1, mode nearest per S2)
    matcap_color = matcap_texture[y, x] # (R, G, B, K)
    R, G, B, K = matcap_color
    
    # 5. Modulate Color
    if shading_color_func is not None:
        # Placeholder for position-dependent color, assuming p is available in context
        # For this self-contained function, we assume shading_color_tuple is used if func is None
        pass
        
    if shading_color_tuple is not None:
        c_r, c_g, c_b = shading_color_tuple
        c_k = 1.0 - (c_r + c_b + c_g)
        final_color = (
            c_r * R +
            c_b * B +
            c_g * G +
            c_k * K
        )
    else:
        final_color = matcap_color[:3] # Return RGB
        
    return final_color
```

**Parameters:**
*   `matcap_texture`: The pre-rendered environment map [S2, unofficial].
*   `shading_color_tuple`: Optional constant RGB color for modulation [S2, unofficial].
*   `shading_color_func`: Optional function for position-dependent color [S2, unofficial].

**Edge Cases:**
*   **Ray parallel to Up Vector:** If $\mathbf{d}$ is parallel to $\mathbf{u}_{world}$, the cross product for $\mathbf{v}_{up}$ becomes zero [S2, unofficial].
*   **Degenerate Reflection:** If the reflection vector magnitude $m$ is near zero, division by zero occurs in the reflection-based method [S1, unofficial].
*   **Boundary Clamping:** Coordinates outside $[0, 1]$ must be clamped to avoid out-of-bounds texture access [S1, unofficial].

## Subtopics

### Reflection-based Matcap
Uses the reflection vector of the view direction against the normal to index the texture, rather than the normal itself [S1, unofficial]. Chosen when the matcap was generated using reflection mapping [S1, unofficial]. [Link to sibling if exists, otherwise note distinction].

### Normal-based Matcap
Uses the surface normal projected onto the view basis [S2, unofficial]. Chosen for standard matcaps generated from environment maps [S2, unofficial]. [Link to sibling if exists].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel. Requires a few dot products, a texture lookup, and basic arithmetic [G].
*   **Memory Complexity:** $O(W \cdot H)$ for the matcap texture [G].
*   **Strengths:** Extremely fast; no real-time light calculations; captures complex global illumination effects baked into the texture [G].
*   **Limitations:** View-dependent appearance only; does not react to dynamic lights or other objects in the scene; requires pre-rendered matcaps for each material [G].
*   **When to use:** Real-time visualization where performance is critical and dynamic lighting is not required [G].
*   **When not to use:** Scenes with dynamic lighting, shadows, or inter-object reflections [G].

## Background
Matcap texturing was popularized in the context of 3D modeling and sculpting software for real-time preview of materials [G]. The technique is referenced in the context of implicit surface rendering by Takikawa et al. 2021 [S1, unofficial]. It is commonly used in neural implicit surface rendering pipelines to provide visually rich materials without the cost of ray marching through participating media or complex light transport [S2, unofficial].

## Sources
[S1] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S2] nmwsharp/neural-implicit-queries, https://github.com/nmwsharp/neural-implicit-queries, fetched 2026-11-04 (unofficial)
