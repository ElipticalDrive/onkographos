# Screen-Aligned Quad Construction

Also called: NDC quad construction, Gaussian splat vertex positioning

## Overview
Constructs a screen-aligned quad for each Gaussian splat in the vertex shader using pre-computed basis vectors to define the quad's orientation and size in Normalized Device Coordinates (NDC) [S1, unofficial].

## How it works
**Inputs:** `pos` (3D world position), `basisVector1` and `basisVector2` (2D screen-space basis vectors), `basisViewport` (scaling factor), `inPos` (local 2D quad coordinates), and `projection` and `modelView` (matrices) [S1, unofficial].

**Outputs:** `clip_position` (4D clip-space position) [S1, unofficial].

**Data Structures:** `ndcCenter` (`vec3`), `ndcOffset` (`vec2`), and `clip_position` (`vec4`) [S1, unofficial].

**Steps:**
1. **Calculate Centroid in NDC:** Transform `pos` through the model-view and projection matrices, then divide the resulting xyz components by the w component [S1, unofficial].
   $$ \text{clipCenter} = \text{projection} \times \text{modelView} \times \text{pos} $$
   $$ \text{ndcCenter} = \frac{\text{clipCenter}.xyz}{\text{clipCenter}.w} $$
   [S1, unofficial]

2. **Calculate Offset in NDC:** Scale the local coordinates `inPos` by the basis vectors, then scale the result by `basisViewport` to convert from pixel units to NDC units [S1, unofficial].
   $$ \text{ndcOffset} = (\text{inPos}.x \times \text{basisVector1} + \text{inPos}.y \times \text{basisVector2}) \times \text{basisViewport} $$
   [S1, unofficial]

3. **Set Final Clip Position:** Combine the NDC center and offset, preserve the depth component, and set the w component to 1.0 [S1, unofficial].
   $$ \text{clip\_position} = \text{vec4}(\text{ndcCenter}.xy + \text{ndcOffset}, \text{ndcCenter}.z, 1.0) $$
   [S1, unofficial]

**Parameters:** `basisViewport` scales by the inverse of $(w/2, h/2)$, where $w$ and $h$ are the canvas width and height [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_screen_aligned_quad(pos, basisVector1, basisVector2, basisViewport, inPos, projection, modelView):
    """Constructs a screen-aligned quad for a Gaussian splat in NDC space."""
    clipCenter = projection @ modelView @ vec4(pos, 1.0)
    ndcCenter = vec3(clipCenter.x / clipCenter.w, clipCenter.y / clipCenter.w, clipCenter.z / clipCenter.w)
    ndcOffset = (inPos.x * basisVector1 + inPos.y * basisVector2) * basisViewport
    clip_position = vec4(ndcCenter.x + ndcOffset.x, ndcCenter.y + ndcOffset.y, ndcCenter.z, 1.0)
    return clip_position
```

## Subtopics

### [RayGS Quad Vertex Computation](25102-raygs-quad-vertex-computation.md)
Generates 3D vertices for a quad surface approximating the Gaussian support, enabling stable ray-based opacity evaluation. Choose this variant when using ray-based rendering instead of rasterization.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] WebGPU Unleashed: A Practical Tutorial, https://shi-yan.github.io/webgpuunleashed/Advanced/gaussian_splatting.html, fetched 2026-10-29 (unofficial)
