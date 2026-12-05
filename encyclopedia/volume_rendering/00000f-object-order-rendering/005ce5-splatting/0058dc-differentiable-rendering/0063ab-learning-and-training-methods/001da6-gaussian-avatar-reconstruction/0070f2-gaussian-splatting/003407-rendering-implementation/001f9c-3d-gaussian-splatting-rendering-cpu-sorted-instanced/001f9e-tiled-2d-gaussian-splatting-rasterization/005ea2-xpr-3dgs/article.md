# XPR-3DGS

Also called: XPR implementation of 3D Gaussian Splatting

## Overview
XPR-3DGS is a point-based differentiable rendering method that implements 3D Gaussian Splatting within the XPR framework [S1, unofficial]. It projects 3D Gaussians to 2D, culls tiles based on conic bounds, and evaluates alpha blending per pixel [S1, unofficial]. It differs from its siblings by providing a high-level, Python-based implementation within the XPR framework that requires significantly fewer lines of code (260–304) than traditional C++/CUDA implementations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of 3D Gaussian primitives defined by `PrimitiveParams`.
*   **Output:** Rendered image colors and alpha values.

**Data Structures:**
The primitive parameters are defined as follows [S1, unofficial]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class PrimitiveParams:
    mu: Array  # (3,) mean in world space
    s: Array   # (3,) scales
    q: Array   # (4,) unit quaternion for rotation
    sh: Array  # (C, 3) spherical harmonic coefficients
    o: Array   # (1,) opacity
```

**Parameters:**
*   `alpha_thresh`: Threshold for opacity to determine visibility. Default value is $1/255$ [S1, unofficial].
*   `z_near`: Near plane distance for camera-space depth check [S1, unofficial].
*   `pixel_info`: Set to `None` because per-pixel evaluation depends only on the 2D pixel coordinates [S1, unofficial].

**Steps:**

1.  **Project:** For each primitive $p$, compute the projection onto the image plane [S1, unofficial].
    *   Compute the world-to-camera projection matrix $R_{w2c}$ [S1, unofficial].
    *   Transform the mean $\mu$ to camera space: $\mu_c = R_{w2c} \mu$ [S1, unofficial].
    *   Compute the 2D mean $\mu_{2D}$ and the 2D covariance $\Sigma_{2D}$ using EWA splatting [S1, unofficial].
    *   Compute the determinant $det$ of $\Sigma_{2D}$ [S1, unofficial].
    *   Compute the conic matrix $\Sigma_{2D}^{-1}$, referred to as `conic_2D` [S1, unofficial].
    *   Compute extents $ex, ey$ from $\Sigma_{2D}$ and $det$ [S1, unofficial].
    *   Compute radius $r$ from $ex, ey$ [S1, unofficial].
    *   Compute the axis-aligned bounding box $aabb$ using $\mu_{2D}, ex, ey$ [S1, unofficial].
    *   Compute tile count $tc$ as the area of $aabb$ in tile units: $tc = (aabb.x_{max} - aabb.x_{min}) \times (aabb.y_{max} - aabb.y_{min})$ [S1, unofficial].
    *   Compute visibility flag: $visible = (det > 0) \land (o \ge \alpha_{thresh}) \land (r > 0) \land (tc > 0) \land (\mu_c[2] > z_{near})$ [S1, unofficial].
    *   Adjust tile count: $tc = tc \times float(visible)$ [S1, unofficial].
    *   Compute view-dependent color $c$ from $\mu$ and spherical harmonics $sh$ [S1, unofficial].
    *   Produce Tile Cull Data ($p_{tcd}$): Concatenate `conic_2D[0,0]`, `conic_2D[0,1]`, `conic_2D[1,1]`, opacity $o$, $\mu_{2D}$, and $visible$ [S1, unofficial].
    *   Produce Shader Data ($p_{sd}$): Concatenate $\mu_{2D}[0]$, $\mu_{2D}[1]$, $-0.5 \times \text{conic\_2D}[0,0]$, $-\text{conic\_2D}[0,1]$, $-0.5 \times \text{conic\_2D}[1,1]$, opacity $o$, and color $c$ [S1, unofficial].

2.  **Tile Cull:** For each tile in the primitive's bounding box, determine if the tile needs to be processed [S1, unofficial].
    *   Unpack `conic`, $o$, $\mu_{2D}$, and $visible$ from $p_{tcd}$ [S1, unofficial].
    *   Check if $\mu_{2D}$ is outside the tile bounds $(tile_{min}, tile_{max})$ [S1, unofficial].
    *   Compute the 2D location $point_{2D}$ inside the tile that maximizes the Gaussian response, which is either $\mu_{2D}$ (if inside the tile) or a point along the edges of the tile facing $\mu_{2D}$ [S1, unofficial].
    *   Compute max contribution power: $dx = \mu_{2D}[0] - point_{2D}[0]$, $dy = \mu_{2D}[1] - point_{2D}[1]$, $power = 0.5 \times (dx^2 \times conic[0] + 2 \times dx \times dy \times conic[1] + dy^2 \times conic[2])$ [S1, unofficial].
    *   Determine tile visibility: $tile\_visible = (power \le \log(o / \alpha_{thresh})) \land visible$ [S1, unofficial].

3.  **Evaluate:** For each pixel $px = (x, y)$ in visible tiles, compute the contribution [S1, unofficial].
    *   Unpack $\mu_{2D}$, `conic`, $o$, and $c$ from $p_{sd}$ [S1, unofficial].
    *   Compute $dx = px[0] - \mu_{2D}[0]$, $dy = px[1] - \mu_{2D}[1]$ [S1, unofficial].
    *   Compute power: $power = dx^2 \times conic[0] + dx \times dy \times conic[1] + dy^2 \times conic[2]$ [S1, unofficial].
    *   Compute alpha: $\alpha = o \times \exp(power)$ [S1, unofficial].
    *   Validate result: $valid = (power \le 0)$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

class PrimitiveParams:
    def __init__(self, mu, s, q, sh, o):
        self.mu = mu  # (3,) mean in world space
        self.s = s    # (3,) scales
        self.q = q    # (4,) unit quaternion for rotation
        self.sh = sh  # (C, 3) spherical harmonic coefficients
        self.o = o    # (1,) opacity

class ProjectResult:
    def __init__(self, depth, visible, tile_cull_data, shader_data, aabb, tile_count):
        self.depth = depth
        self.visible = visible
        self.tile_cull_data = tile_cull_data
        self.shader_data = shader_data
        self.aabb = aabb
        self.tile_count = tile_count

class EvaluateResult:
    def __init__(self, alpha, valid, color):
        self.alpha = alpha
        self.valid = valid
        self.color = color

class MethodSpec:
    def __init__(self, project, tile_cull, pixel_info, evaluate):
        self.project = project
        self.tile_cull = tile_cull
        self.pixel_info = pixel_info
        self.evaluate = evaluate

# Standard graphics operations omitted for brevity [G]
# def compute_cov_2D(scales, quaternion, mu_c, R_w2c, cam, cfg): ...
# def compute_extents(cov_2D, det, opacity, cfg): ...
# def get_bounding_box(mu_2D, ex, ey, cfg): ...
# def compute_color(mu, sh, view): ...

def project(p, cam, view, cfg):
    # Compute world-to-camera projection matrix R_w2c [G]
    R_w2c = view.projection_matrix @ view.camera_matrix
    # Transform mean to camera space
    mu_c = R_w2c @ p.mu
    # Compute 2D mean via perspective division
    mu_2D = mu_c[:2] / mu_c[2]
    # Compute 2D covariance, determinant via EWA splatting [G]
    cov_2D, det, _ = compute_cov_2D(p.s, p.q, mu_c, R_w2c, cam, cfg)
    # Compute conic matrix (inverse of projected covariance)
    con_2D = np.linalg.inv(cov_2D)
    # Compute extents from covariance and determinant [G]
    ex, ey = compute_extents(cov_2D, det, p.o, cfg)
    # Compute radius
    r = math.sqrt(ex**2 + ey**2)
    # Compute axis-aligned bounding box [G]
    aabb = get_bounding_box(mu_2D, ex, ey, cfg)
    # Compute tile count as area in tile units
    tc = (aabb.x_max - aabb.x_min) * (aabb.y_max - aabb.y_min)
    # Compute visibility flag
    visible = (det > 0) and (p.o >= cfg.alpha_thresh) and (r > 0) and (tc > 0) and (mu_c[2] > cfg.z_near)
    tc *= float(visible)
    # Compute view-dependent color from spherical harmonics [G]
    c = compute_color(p.mu, p.sh, view)
    # Produce tile cull data
    p_tcd = (con_2D[0,0], con_2D[0,1], con_2D[1,1], p.o, mu_2D, visible)
    # Produce shader data
    p_sd = (mu_2D[0], mu_2D[1], -0.5*con_2D[0,0], -con_2D[0,1], -0.5*con_2D[1,1], p.o, c)
    return ProjectResult(depth=mu_c[2], visible=visible, tile_cull_data=p_tcd, shader_data=p_sd, aabb=aabb, tile_count=tc)

def tile_cull(tile_min, tile_max, p_tcd, cfg):
    conic, o, mu_2D, visible = p_tcd
    mu_outside = (mu_2D[0] < tile_min[0]) or (mu_2D[0] > tile_max[0]) or (mu_2D[1] < tile_min[1]) or (mu_2D[1] > tile_max[1])
    # Compute location of the 2D point inside the tile that maximizes the response
    # This is either mu_2D (if inside) or a point along the edges facing mu_2D [G]
    point_2D = np.clip(mu_2D, tile_min, tile_max)
    # Compute max contribution power of 2D Gaussian
    dx = mu_2D[0] - point_2D[0]
    dy = mu_2D[1] - point_2D[1]
    power = 0.5 * (dx*dx*conic[0] + 2*dx*dy*conic[1] + dy*dy*conic[2])
    # Keep tile iff max contribution to tile satisfies: o * exp(-power) >= alpha_thresh
    tile_visible = (power <= math.log(o / cfg.alpha_thresh)) and visible
    return tile_visible

def evaluate(px_data, p_sd):
    mu_2D, conic, o, c = p_sd
    dx = px_data[0] - mu_2D[0]
    dy = px_data[1] - mu_2D[1]
    power = dx * dx * conic[0] + dx * dy * conic[1] + dy * dy * conic[2]
    alpha = o * math.exp(power)
    valid = power <= 0.
    return EvaluateResult(alpha=alpha, valid=valid, color=c)

XPR_3DGS = MethodSpec(project=project, tile_cull=tile_cull, pixel_info=None, evaluate=evaluate)
```

## Operating characteristics
*   **Performance:** XPR-3DGS is slower than the Base implementation on Synthetic datasets (0.76x FPS) due to JAX kernel launch overhead being significant at very high frame rates [S1, unofficial]. On 360 and T&T datasets, it achieves 0.95x and 0.96x FPS respectively [S1, unofficial].
*   **Code Size:** Requires only 260 to 304 lines of Python, significantly fewer than Base implementations (e.g., 2,153 lines for 3DGS) [S1, unofficial].
*   **Strengths:** High-level interface enables rapid prototyping; fewer lines of code reduce implementation complexity [S1, unofficial].
*   **Limitations:** JAX overhead impacts performance at very high frame rates; pixel evaluation depends only on 2D coordinates, which may be less flexible than methods using per-pixel world-space ray directions [S1, unofficial].

## Background
XPR-3DGS is an implementation of 3D Gaussian Splatting within the XPR framework, which is an extensible cross-platform point-based differentiable renderer [S1, unofficial]. It utilizes EWA splatting for projection [S1, unofficial].

## Sources
[S1] XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer, https://doi.org/10.48550/arxiv.2606.11529, fetched 2026-10-26 (unofficial)
