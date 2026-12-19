# Gsplat Transformation

Also called: Gsplat scaling, Gsplat rotation, Gsplat translation, Gsplat recoloring, TransformGsplat

## Overview
The Gsplat Transformation method applies affine and color modifications to individual 3D Gaussian splats within a rendering pipeline [S1, unofficial]. It solves the problem of efficiently updating splat attributes (position, scale, orientation, and color) in memory before rasterization [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A `gsplat` structure containing splat attributes and a set of transformation parameters (`scale`, `rotate`, `translate`, `recolor`) [S1, unofficial].
- Output: A modified `gsplat` structure with updated attributes [S1, unofficial].

**Data Structures:**
The `gsplat` structure contains the following fields [S1, unofficial]:
- `flags`: Integer or bitmask indicating the active state of the splat.
- `center`: 3D vector ($\mathbb{R}^3$) representing the splat's position.
- `scales`: 3D vector ($\mathbb{R}^3$) representing the anisotropic scale along principal axes.
- `quaternion`: 4D vector ($\mathbb{R}^4$) representing the rotation.
- `rgba`: 4D vector ($\mathbb{R}^4$) representing the color and opacity.

**Steps:**
1. **Initialization:** Create a copy of the input `gsplat` structure to serve as the output [S1, unofficial].
2. **Activity Check:** Evaluate the condition `isGsplatActive(gsplat.flags)` [S1, unofficial]. If the splat is inactive, skip further transformations and return the copy [S1, unofficial].
3. **Scaling:** If a `scale` parameter is provided:
   - Update the center position: $\mathbf{c}_{new} = \text{scale} \cdot \mathbf{c}_{old}$ [S1, unofficial].
   - Update the scales: $\mathbf{s}_{new} = \text{scale} \cdot \mathbf{s}_{old}$ [S1, unofficial].
4. **Rotation:** If a rotation quaternion $\mathbf{q}_{rot}$ is provided:
   - Rotate the center: $\mathbf{c}_{new} = \text{quatVec}(\mathbf{q}_{rot}, \mathbf{c}_{old})$ [S1, unofficial].
   - Update the splat's orientation quaternion: $\mathbf{q}_{new} = \text{quatQuat}(\mathbf{q}_{rot}, \mathbf{q}_{old})$ [S1, unofficial].
5. **Translation:** If a translation vector $\mathbf{t}$ is provided:
   - Update the center: $\mathbf{c}_{new} = \mathbf{c}_{old} + \mathbf{t}$ [S1, unofficial].
6. **Recoloring:** If a recolor vector $\mathbf{r}$ is provided:
   - Update the color: $\mathbf{c}_{color, new} = \mathbf{c}_{color, old} \odot \mathbf{r}$ (component-wise multiplication) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_gsplat(gsplat, scale=None, rotate=None, translate=None, recolor=None):
    # Step 1: Copy input to output
    out = copy(gsplat)
    
    # Step 2: Check activity
    if not is_gsplat_active(out.flags):
        return out
    
    # Step 3: Scaling
    if scale is not None:
        out.center = [c * scale for c in out.center]
        out.scales = [s * scale for s in out.scales]
        
    # Step 4: Rotation
    if rotate is not None:
        out.center = quat_vec_rotate(rotate, out.center)
        out.quaternion = quat_multiply(rotate, out.quaternion)
        
    # Step 5: Translation
    if translate is not None:
        out.center = [c + t for c, t in zip(out.center, translate)]
        
    # Step 6: Recoloring
    if recolor is not None:
        out.rgba = [c * r for c, r in zip(out.rgba, recolor)]
        
    return out

def copy(obj):
    """[G] Shallow copy of the gsplat structure."""
    import copy as cp
    return cp.copy(obj)

def is_gsplat_active(flags):
    """[G] Checks if the active bit is set in the flags bitmask."""
    return (flags & 1) != 0

def quat_vec_rotate(q, v):
    """[G] Standard quaternion-vector rotation: v' = v + 2*w*(q_abc x v) + 2*(q_abc x (q_abc x v))."""
    w, x, y, z = q
    vx, vy, vz = v
    ux = 2 * (y * vz - z * vy)
    uy = 2 * (z * vx - x * vz)
    uz = 2 * (x * vy - y * vx)
    return [
        vx + w * ux + (y * uz - z * uy),
        vy + w * uy + (z * ux - x * uz),
        vz + w * uz + (x * uy - y * ux)
    ]

def quat_multiply(q1, q2):
    """[G] Standard quaternion multiplication."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    )
```

**Parameters:**
- `scale`: Scalar or 3D vector for scaling [S1, unofficial].
- `rotate`: 4D vector (quaternion) for rotation [S1, unofficial].
- `translate`: 3D vector for translation [S1, unofficial].
- `recolor`: 4D vector (RGBA) for color multiplication [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Quaternion normalization should be maintained after multiplication to avoid drift [G].
- **Boundaries:** The source does not specify handling for out-of-bounds coordinates [S1, unofficial].
- **Degenerate Input:** If `gsplat` is null or uninitialized, behavior is undefined [G].

## Subtopics

### [Gsplat Split and Combine](8494-gsplat-split-and-combine.md)
Provides a bidirectional interface for decomposing and reconstructing `Gsplat` data structures. It differs by operating on explicit memory layout for flexible data manipulation rather than direct attribute mutation [G]. Choose it when field-level data transfer or partial reconstruction is required without restructuring geometry.

### [Runtime Style/Shape Transformation via MLP Encoders](11469-runtime-style-shape-transformation-via-mlp-encoders.md)
Enables real-time contextual translation of Gaussian Splatting objects using MLP-based encoders. It differs by modulating parameters via learned representations rather than explicit affine transforms. Choose it when instant asset state changes (e.g., burning, frozen) are needed in interactive scenes.

### [Point Gaussian Representation](22778-point-gaussian-representation.md)
Renders datasets using 2D image sprites at data points. It differs by replacing 3D geometry with 2D sprites rather than transforming 3D Gaussian primitives. Choose it when sprite-based rendering is preferred over explicit 3D primitive construction.

## Operating characteristics
Not given in the sources.

## Background
The method originates from the `sparkjsdev/spark` repository [S1, unofficial]. It builds on the splatting family's principle of treating volumetric data as geometric primitives [G].

## Sources
[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
