# Gradient w.r.t Source/Detector Geometry

Also called: Cone Beam Geometry Gradient, Cone Beam Geometry Gradient CUDA Kernel, Gradient of Projection Error w.r.t Source and Detector Positions

## Overview
Computes the gradient of the forward projection loss with respect to the 3D positions of the X-ray source and the detector panel [S1, unofficial]. It sets itself apart from standard back-projection by providing the adjoint of the geometric perturbation, enabling differentiable tomographic reconstruction where the camera geometry is an optimization variable [S1, unofficial].

## How it works
**Inputs:**
- `volume`: 3D volume data in a bricked layout with a 1-voxel zero border on every side [S1, unofficial].
- `sources`: Tensor of shape `[V, 3]` containing source positions for $V$ views [S1, unofficial].
- `detectors`: Tensor of shape `[R, 3]` containing detector element positions for $R$ rays [S1, unofficial].
- `box`: Array of 12 floats: `[cx, cy, cz, hx, hy, hz, inv_vx, inv_vy, inv_vz, cx_stored, cy_stored, cz_stored]` defining the volume center, half-extents, inverse voxel spacing, and stored coordinate of the center [S1, unofficial].
- `grad`: Tensor of shape `[R, C]` containing upstream gradients for $C$ channels [S1, unofficial].
- `n`: Number of sample points along each ray [S1, unofficial].
- `view_indices`: Array of shape `[R]` mapping each ray to its corresponding view index [S1, unofficial].

**Outputs:**
- `grad_sources`: Tensor of shape `[V, 3]` storing the gradient of the loss with respect to each source position [S1, unofficial].
- `grad_detectors`: Tensor of shape `[R, 3]` storing the gradient of the loss with respect to each detector position [S1, unofficial].

**Data Structures:**
- `ConeRay`: Struct holding ray geometry.
  - `px, py, pz`: Starting position in stored voxel coordinates.
  - `sx, sy, sz`: Step size in stored voxel coordinates.
  - `weight`: Step length (span / $n$).
  - `entry, exit`: Entry and exit distances along the ray from the source.
  - `length`: Total ray length.
  - `ex, ey, ez`: Unit direction vector components.
  - `entry_axis, exit_axis`: Axis indices (-1 if source/detector) where entry/exit occurs.
- `Layout`: Struct for volume indexing.
  - `X, Y, Z`: Dimensions.
  - `bricks_x, row, plane`: Stride components for brick-based memory access.

**Algorithm Steps:**

1.  **Initialization**: For each thread processing a ray $r$ and channel $c$:
    - Fetch gradient $g = \text{grad}[r][c]$ [S1, unofficial].
    - If any $g[c] \neq 0$, proceed; otherwise skip [S1, unofficial].
    - Construct `ConeRay` from `sources` and `detectors` using `cone_ray()` [S1, unofficial].
    - If the ray is invalid (misses volume or zero length), skip [S1, unofficial].
    - Initialize accumulators: $F = 0$, $G[3] = \{0, 0, 0\}$, $M[3] = \{0, 0, 0\}$, and `loaded` index = `0xffffffff` [S1, unofficial].

2.  **Ray Sampling Loop**: For $k$ from $0$ to $n-1$:
    - Calculate sample position in stored voxel coordinates:
      $$ p_x = px + k \cdot sx, \quad p_y = py + k \cdot sy, \quad p_z = pz + k \cdot sz $$
    - Determine the 8-voxel stencil index. If `s.index != loaded`:
      - Fetch the 8 voxel values from the volume at the stencil corners [S1, unofficial].
      - Store them in a temporary buffer $v[q]$ [S1, unofficial].
      - Set `loaded = s.index` [S1, unofficial].
    - Compute trilinear interpolation value $f$ and its spatial derivatives $f_x, f_y, f_z$ with respect to the sample position [S1, unofficial].
    - Compute weight $w = (k + 0.5) / n$ [S1, unofficial].
    - Accumulate:
      $$ F \leftarrow F + f $$
      $$ G[0] \leftarrow G[0] + f_x, \quad G[1] \leftarrow G[1] + f_y, \quad G[2] \leftarrow G[2] + f_z $$
      $$ M[0] \leftarrow M[0] + w \cdot f_x, \quad M[1] \leftarrow M[1] + w \cdot f_y, \quad M[2] \leftarrow M[2] + w \cdot f_z $$

3.  **Geometry Gradient Calculation**:
    - Let $E = (ex, ey, ez)$, $L = length$, $\tau_e = entry / L$, $\tau_x = exit / L$, $\delta = \tau_x - \tau_e$, and $step = weight$ [S1, unofficial].
    - Scale $G$ and $M$ by the box inverse voxel spacing components (indices 6, 7, 8 in `box`) [S1, unofficial].
    - Compute dot products:
      $$ GE = \sum_{a=0}^{2} G[a] \cdot E[a] $$
      $$ ME = \sum_{a=0}^{2} M[a] \cdot E[a] $$
    - Compute scalar terms:
      $$ \text{along} = \delta \cdot F / n $$
      $$ \text{ends} = L \cdot F / n $$
    - For each axis $a \in \{0, 1, 2\}$:
      $$ H = \tau_e \cdot G[a] + \delta \cdot M[a] $$
      $$ gd[a] = \text{along} \cdot E[a] / L + step \cdot H $$
      $$ gs[a] = step \cdot G[a] - gd[a] $$

4.  **Boundary Corrections**:
    - If $a == \text{exit\_axis}$:
      $$ c = (\text{ends} + step \cdot ME) / E[a] $$
      $$ gs[a] \leftarrow gs[a] - c \cdot (1 - \tau_x) $$
      $$ gd[a] \leftarrow gd[a] - c \cdot \tau_x $$
    - If $a == \text{entry\_axis}$:
      $$ c = (-\text{ends} + step \cdot (GE - ME)) / E[a] $$
      $$ gs[a] \leftarrow gs[a] - c \cdot (1 - \tau_e) $$
      $$ gd[a] \leftarrow gd[a] - c \cdot \tau_e $$

5.  **Output and Reduction**:
    - Write `grad_detectors[3*r + a] = gd[a]` for active rays [S1, unofficial].
    - Reduce $gs[a]$ across the warp using shuffle operations [S1, unofficial].
    - If the thread is the first in the warp and the total sum is non-zero, `atomicAdd` to `grad_sources[3*view + a]` [S1, unofficial].

**Pseudocode (Python-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cone_geometry_grad(volume, sources, detectors, box, grad, n, view_indices):
    """
    Computes gradients w.r.t source and detector positions.
    volume: 3D array with 1-voxel border, bricked.
    sources: [V, 3]
    detectors: [R, 3]
    box: [cx, cy, cz, hx, hy, hz, inv_vx, inv_vy, inv_vz, cx_s, cy_s, cz_s]
    grad: [R, C]
    n: int
    view_indices: [R]
    """
    V = len(sources)
    R = len(detectors)
    C = grad.shape[1]
    
    grad_sources = [[0.0, 0.0, 0.0] for _ in range(V)]
    grad_detectors = [[0.0, 0.0, 0.0] for _ in range(R)]
    
    cx, cy, cz = box[0], box[1], box[2]
    hx, hy, hz = box[3], box[4], box[5]
    inv_vx, inv_vy, inv_vz = box[6], box[7], box[8]
    cx_s, cy_s, cz_s = box[9], box[10], box[11]
    
    def clip_ray(source, detector):
        sx, sy, sz = source
        dx, dy, dz = detector[0] - sx, detector[1] - sy, detector[2] - sz
        L = math.sqrt(dx*dx + dy*dy + dz*dz)
        if L <= 0: return None
        ux, uy, uz = dx/L, dy/L, dz/L
        ox, oy, oz = sx - cx, sy - cy, sz - cz
        entry, exit_t = 0.0, L
        entry_axis, exit_axis = -1, -1
        missed = False
        for axis, origin, direction, half in [(0, ox, ux, hx), (1, oy, uy, hy), (2, oz, uz, hz)]:
            if abs(direction) > 1.1920929e-7:
                t0, t1 = (-half - origin)/direction, (half - origin)/direction
                lower, upper = (t0, t1) if t0 < t1 else (t1, t0)
                if lower > entry:
                    entry, entry_axis = lower, axis
                if upper < exit_t:
                    exit_t, exit_axis = upper, axis
            elif abs(origin) > half:
                missed = True
        if missed or (exit_t - entry) <= 0: return None
        span = exit_t - entry
        weight = span / n
        first_t = entry + 0.5 * weight
        px = (first_t * ux + ox) * inv_vx + cx_s
        py = (first_t * uy + oy) * inv_vy + cy_s
        pz = (first_t * uz + oz) * inv_vz + cz_s
        sx_step = weight * ux * inv_vx
        sy_step = weight * uy * inv_vy
        sz_step = weight * uz * inv_vz
        return {'px': px, 'py': py, 'pz': pz, 'sx': sx_step, 'sy': sy_step, 'sz': sz_step,
                'weight': weight, 'entry': entry, 'exit': exit_t, 'length': L,
                'ex': ux, 'ey': uy, 'ez': uz, 'entry_axis': entry_axis, 'exit_axis': exit_axis}

    def trilinear_derivs(v, x, y, z):
        # v is [2,2,2] tensor of voxel values
        dx, dy, dz = x - math.floor(x), y - math.floor(y), z - math.floor(z)
        # Precompute weights
        w000 = (1-dx)*(1-dy)*(1-dz)
        w100 = dx*(1-dy)*(1-dz)
        w010 = (1-dx)*dy*(1-dz)
        w110 = dx*dy*(1-dz)
        w001 = (1-dx)*(1-dy)*dz
        w101 = dx*(1-dy)*dz
        w011 = (1-dx)*dy*dz
        w111 = dx*dy*dz
        f = (w000*v[0][0][0] + w100*v[1][0][0] + w010*v[0][1][0] + w110*v[1][1][0] +
             w001*v[0][0][1] + w101*v[1][0][1] + w011*v[0][1][1] + w111*v[1][1][1])
        fx = (w100-v[0][0][0] + w110-v[0][1][0] + w101-v[0][0][1] + w111-v[0][1][1])
        fy = (w010-v[0][0][0] + w110-v[1][0][0] + w011-v[0][0][1] + w111-v[1][0][1])
        fz = (w001-v[0][0][0] + w101-v[1][0][0] + w011-v[0][1][0] + w111-v[1][1][0])
        return f, fx, fy, fz

    for r in range(R):
        det = detectors[r]
        view_idx = view_indices[r]
        src = sources[view_idx]
        ray = clip_ray(src, det)
        if ray is None: continue
        
        F = 0.0
        G = [0.0, 0.0, 0.0]
        M = [0.0, 0.0, 0.0]
        loaded_idx = -1
        
        for k in range(n):
            px = ray['px'] + k * ray['sx']
            py = ray['py'] + k * ray['sy']
            pz = ray['pz'] + k * ray['sz']
            
            # Stencil index calculation (simplified for pseudocode)
            x0, y0, z0 = int(math.floor(px)), int(math.floor(py)), int(math.floor(pz))
            stencil_idx = (z0 * volume.shape[1] + y0) * volume.shape[0] + x0
            if stencil_idx != loaded_idx:
                # Fetch 8 voxels from volume at stencil corners
                v = [[[[volume[x][y][z] for z in range(z0, z0+2)] for y in range(y0, y0+2)] for x in range(x0, x0+2)]]
                loaded_idx = stencil_idx
            
            f, fx, fy, fz = trilinear_derivs(v, px, py, pz)
            w = (k + 0.5) / n
            
            F += f
            G[0] += fx; G[1] += fy; G[2] += fz
            M[0] += w * fx; M[1] += w * fy; M[2] += w * fz
            
        # Scale G and M by inverse voxel spacing
        G[0] *= inv_vx; G[1] *= inv_vy; G[2] *= inv_vz
        M[0] *= inv_vx; M[1] *= inv_vy; M[2] *= inv_vz
        
        E = [ray['ex'], ray['ey'], ray['ez']]
        L = ray['length']
        tau_e = ray['entry'] / L
        tau_x = ray['exit'] / L
        delta = tau_x - tau_e
        step = ray['weight']
        
        GE = sum(G[a] * E[a] for a in range(3))
        ME = sum(M[a] * E[a] for a in range(3))
        
        along = delta * F / n
        ends = L * F / n
        
        gd = [0.0, 0.0, 0.0]
        gs = [0.0, 0.0, 0.0]
        
        for a in range(3):
            H = tau_e * G[a] + delta * M[a]
            gd[a] = along * E[a] / L + step * H
            gs[a] = step * G[a] - gd[a]
            
            if a == ray['exit_axis']:
                c = (ends + step * ME) / E[a]
                gs[a] -= c * (1 - tau_x)
                gd[a] -= c * tau_x
                
            if a == ray['entry_axis']:
                c = (-ends + step * (GE - ME)) / E[a]
                gs[a] -= c * (1 - tau_e)
                gd[a] -= c * tau_e
                
        grad_detectors[r] = gd
        grad_sources[view_idx][0] += gs[0]
        grad_sources[view_idx][1] += gs[1]
        grad_sources[view_idx][2] += gs[2]
        
    return grad_sources, grad_detectors
```

**Parameters:**
- `C`: Template parameter for the number of channels in the volume and gradient tensors [S1, unofficial].
- `_VOLUME_BLOCK`: CUDA thread block dimensions `(32, 4, 1)` [S1, unofficial].
- `_FDK_DEPTH`: Integer `4`, used in depth calculation for the volume grid [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero-Length Rays**: If the source and detector positions are identical, `cone_ray` returns false, and the ray is skipped [S1, unofficial].
- **Missed Volume**: If the ray does not intersect the volume box, it is skipped [S1, unofficial].
- **Precision**: The method relies on float32 arithmetic. The adjoint property holds up to the order of float32 additions [S1, unofficial].
- **Boundary Conditions**: The volume is padded with a 1-voxel zero border, eliminating the need for bounds checks during voxel fetching [S1, unofficial].

## Subtopics

### [Differentiable Detector Panel Model](21376-differentiable-detector-panel-model.md)
A soft-recording mechanism for particle detector panels that allows gradients to flow with respect to panel position and size, even for particles passing outside physical boundaries.

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of rays $R$, views $V$, and samples $n$ [S1, unofficial]. The kernel launch bounds are set to 128 threads [S1, unofficial].
- **Memory Complexity**: Linear with respect to the volume size and batch size [S1, unofficial]. Bricks of $4 \times 4 \times 4$ voxels are used to keep 8 voxels in one or two 256-byte blocks [S1, unofficial].
- **Performance**: On an RTX 2080 Ti, for a $512 \times 512$ resolution, batch 4, 360 views, the CUDA exact backend performs the adjoint in ~1.963 ms (Parallel) or ~2.983 ms (Fan) [S1, unofficial].
- **Strengths**: Exact adjoint of the forward projection; efficient memory access via bricked layout and vector loads for interleaved channels [S1, unofficial].
- **Limitations**: Requires the volume to be in a specific bricked layout with a zero border; limited to float32 precision [S1, unofficial].

## Background
Originated in the `torchtomo` library by the ITU-BIAI group, this method implements the geometry gradient for cone-beam tomography using CUDA kernels compiled at runtime via NVRTC [S1, unofficial]. It is part of a differentiable tomography framework that supports sparse adjoints and parallel-beam grid caches [S1, unofficial].

## Sources
[S1] itu-biai/torchtomo, https://github.com/itu-biai/torchtomo, fetched 2026-10-27 (unofficial)
