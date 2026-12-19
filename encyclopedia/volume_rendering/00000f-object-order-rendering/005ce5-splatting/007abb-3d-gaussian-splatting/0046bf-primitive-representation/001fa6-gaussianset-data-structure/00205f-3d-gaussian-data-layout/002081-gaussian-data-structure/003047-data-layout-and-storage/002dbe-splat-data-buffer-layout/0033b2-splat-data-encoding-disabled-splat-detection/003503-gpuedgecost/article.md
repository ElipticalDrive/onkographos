# GpuEdgeCost

Also called: GPU edge-cost evaluator

## Overview
`GpuEdgeCost` is a WebGPU compute shader that evaluates the L2 field-error cost for merging pairs of 3D Gaussians, mirroring the logic of the CPU `computeEdgeCost` function [S1]. It utilizes WGSL shaders and storage buffers to handle large datasets in batches, overcoming GPU memory binding limits [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   **Splat Data Buffer (`splatBuf`)**: Interleaved storage of all splat attributes. Size is `maxN * SPLAT_STRIDE * 4` bytes [S1].
*   **Neighbor Row Buffer (`nbRowBuf`)**: Array of `u32` containing neighbor row indices for the current dispatch batch. Size is `slotsPerBatch * 4` bytes [S1].
*   **Uniforms Buffer**: Contains `slotBase` (`u32`) and `slotCount` (`u32`) [S1].
*   **Host-side Validation**: The host must ensure `numSplats <= maxN`, `outCosts` length equals `nbRows` length, and `nbRows` length is a multiple of `k` [S1].

**Outputs:**
*   **Costs Buffer (`outBuf`)**: Array of `f32` storing the calculated cost per slot. Size is `slotsPerBatch * 4` bytes [S1].

### Data Structures
**Splat Storage Layout (Interleaved, Stride `SPLAT_STRIDE`):**
Each splat occupies `SPLAT_STRIDE` floats [S1]. The layout is:
*   `[0..2]`: Mean position `xyz` (`f32`)
*   `[3..8]`: Covariance matrix $\Sigma$ elements `xx, xy, xz, yy, yz, zz` (`f32`)
*   `[9]`: Sqrt determinant `sqrtDet` (`f32`)
*   `[10]`: Alpha `alpha` (`f32`)
*   `[11]`: Mass `mass` (`f32`)
*   `[12..14]`: Base color `rgb` (`f32`)
*   `[15]`: Squared norm of base color `|base|²` (`f32`)

**Constants:**
*   `SPLAT_STRIDE`: Equal to `CACHE_STRIDE` [S1].
*   `SENTINEL`: `0xFFFFFFFF` (`u32`), indicating an empty slot [S1].
*   `EPS_COV`: Small epsilon added to covariance diagonal terms to prevent singularity [S1].
*   `PI_1_5`: Constant $\pi^{1.5}$ [S1].
*   `COLOR_WEIGHT`: Weighting factor for color distance in the final cost [S1].

### Algorithm Steps
The host manages batching to respect the WebGPU limit of 65,535 workgroups per dimension [S1]. Each workgroup contains 64 threads [S1].

1.  **Batch Setup**:
    *   Calculate `numBatches = ceil(s / slotsPerBatch)`, where `s` is the total number of slots [S1].
    *   Iterate `batch` from `0` to `numBatches - 1`:
        *   `slotBase = batch * slotsPerBatch`
        *   `slotCount = min(slotsPerBatch, s - slotBase)` [S1]
        *   Copy the slice of `nbRows` from `slotBase` to `slotCount` into `nbRowBuf` [S1].
        *   Dispatch the compute shader with `slotBase` and `slotCount` in the uniforms buffer [S1].
        *   Read `slotCount * 4` bytes from `outBuf` into a scratch buffer `outScratch` [S1].
        *   Copy the first `slotCount` elements from `outScratch` to `outCosts` starting at index `slotBase` [S1].

2.  **Compute Shader Execution (Per Thread)**:
    *   Each thread processes one dense slot [S1].
    *   Get global ID `gid.x`. Set `bid = gid.x` [S1].
    *   If `bid >= uniforms.slotCount`, return [S1].
    *   Read `row = nbRow[bid]` from `nbRowBuf` [S1].
    *   If `row == SENTINEL`, set `costs[bid] = 0.0` and return [S1].
    *   Calculate offsets:
        *   `io = ((uniforms.slotBase + bid) / K) * SPLAT_STRIDE` [S1]
        *   `jo = row * SPLAT_STRIDE` [S1].
    *   Load Splat `i` data from `splatBuf` at `io`: `mui`, `si` (6 elements), `sdi`, `ai`, `mi`, `bi`, `bni` [S1].
    *   Load Splat `j` data from `splatBuf` at `jo`: `muj`, `sj`, `sdj`, `aj`, `mj`, `bj`, `bnj` [S1].

3.  **Merge Calculation**:
    *   **Merge Weights**:
        *   `W = mi + mj`
        *   `pi_ = select(0.5, mi / W, W > 0.0)`
        *   `pj_ = 1.0 - pi_` [S1]
    *   **Merged Mean**:
        *   `mm = pi_ * mui + pj_ * muj`
        *   `di = mui - mm`
        *   `dj = muj - mm` [S1]
    *   **Merged Covariance**:
        *   Calculate `sm` (6 elements). For diagonal terms (indices 0, 3, 5), add `EPS_COV` [S1].
        *   Example for `xx` (index 0): `sm[0] = pi_ * (di.x * di.x + si[0]) + pj_ * (dj.x * dj.x + sj[0]) + EPS_COV` [S1]
        *   Similar formulas apply for other elements using corresponding components of `di` and `dj` [S1].
    *   **Merged Determinant**:
        *   Calculate `detm` using cofactor expansion of `sm` [S1].
        *   Clamp `detm` to `1e-30` [S1].
        *   `sqrtDetM = sqrt(detm)` [S1].
    *   **Merged Opacity**:
        *   Compute eigenvalues `e = eig3(sm)` [S1].
        *   Scales `s0, s1, s2 = sqrt(max(e.x/y/z, 1e-18))` [S1].
        *   `ellipsoidArea = ellipsoidArea(s0, s1, s2)` [S1].
        *   `am = min(1.0, W / max(ellipsoidArea, 1e-30))` [S1].
    *   **Color Terms**:
        *   `bij = dot(bi, bj)`
        *   `bim = pi_ * bni + pj_ * bij`
        *   `bjm = pi_ * bij + pj_ * bnj`
        *   `bnm = pi_ * pi_ * bni + 2.0 * pi_ * pj_ * bij + pj_ * pj_ * bnj` [S1]

4.  **Error Cost Calculation**:
    *   **Self-Interaction Terms**:
        *   `selfI = ai * ai * bni * PI_1_5 * sdi` [S1]
        *   `selfJ = aj * aj * bnj * PI_1_5 * sdj` [S1]
        *   `selfM = am * am * bnm * PI_1_5 * sqrtDetM` [S1]
    *   **Cross-Gaussian Products**:
        *   `cIJ = crossG(sdi, sdj, si+sj, mui-muj)` [S1]
        *   `cIM = crossG(sdi, sqrtDetM, si+sm, di)` [S1]
        *   `cJM = crossG(sdj, sqrtDetM, sj+sm, dj)` [S1].
    *   **Total Error E**:
        *   `E = selfI + selfJ + selfM + 2.0 * ai * aj * bij * cIJ - 2.0 * ai * am * bim * cIM - 2.0 * aj * am * bjm * cJM` [S1]

5.  **Final Cost Assembly**:
    *   Calculate color distance squared: `dc2 = bni + bnj - 2.0 * bij` [S1]
    *   Clamp `dc2` to `0.0` if negative (to handle float noise) [S1].
    *   `costs[bid] = select(E, 0.0, E < 0.0) + COLOR_WEIGHT * select(dc2, 0.0, dc2 < 0.0)` [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants (values not provided in sources)
SPLAT_STRIDE = CACHE_STRIDE
EPS_COV = 1e-12
COLOR_WEIGHT = 1.0
PI_1_5 = 3.141592653589793 ** 1.5

def gpu_edge_cost_dispatch(nb_rows, splat_data, max_n, splat_stride, slots_per_batch=4194240):
    s = len(nb_rows)
    # K is the number of neighbors per splat (nb_rows length / s)
    K = len(nb_rows) // s
    num_batches = (s + slots_per_batch - 1) // slots_per_batch
    out_costs = [0.0] * s
    
    # Host manages buffers
    splat_buf = [0.0] * (max_n * splat_stride)
    nb_row_buf = [0] * slots_per_batch
    out_buf = [0.0] * slots_per_batch
    
    # Write splat data once
    for idx in range(len(splat_data)):
        splat_buf[idx] = splat_data[idx]
        
    for batch in range(num_batches):
        slot_base = batch * slots_per_batch
        slot_count = min(slots_per_batch, s - slot_base)
        
        # Prepare nbRow buffer for this batch
        for i in range(slot_count):
            nb_row_buf[i] = nb_rows[slot_base + i]
        
        # Dispatch Compute Shader (simulated)
        for gid in range(slot_count):
            compute_edge_cost(gid, slot_base, slot_count, nb_row_buf, splat_buf, out_buf, K)
        
        # Read results
        for i in range(slot_count):
            out_costs[slot_base + i] = out_buf[i]
            
    return out_costs

def compute_edge_cost(gid, slot_base, slot_count, nb_row, splat_buf, costs, K):
    bid = gid
    if bid >= slot_count:
        return

    row = nb_row[bid]
    if row == 0xFFFFFFFF:  # SENTINEL
        costs[bid] = 0.0
        return

    # Offsets
    io = ((slot_base + bid) // K) * SPLAT_STRIDE
    jo = row * SPLAT_STRIDE

    # Load Splat i
    mui = splat_buf[io : io+3]
    si = splat_buf[io+3 : io+9]
    sdi = splat_buf[io+9]
    ai = splat_buf[io+10]
    mi = splat_buf[io+11]
    bi = splat_buf[io+12 : io+15]
    bni = splat_buf[io+15]

    # Load Splat j
    muj = splat_buf[jo : jo+3]
    sj = splat_buf[jo+3 : jo+9]
    sdj = splat_buf[jo+9]
    aj = splat_buf[jo+10]
    mj = splat_buf[jo+11]
    bj = splat_buf[jo+12 : jo+15]
    bnj = splat_buf[jo+15]

    # Merge Weights
    W = mi + mj
    pi_ = mi / W if W > 0.0 else 0.5
    pj_ = 1.0 - pi_

    # Merged Mean
    mm = [pi_ * mui[k] + pj_ * muj[k] for k in range(3)]
    di = [mui[k] - mm[k] for k in range(3)]
    dj = [muj[k] - mm[k] for k in range(3)]

    # Merged Covariance
    sm = [0.0] * 6
    sm[0] = pi_ * (di[0]**2 + si[0]) + pj_ * (dj[0]**2 + sj[0]) + EPS_COV
    sm[1] = pi_ * (di[0]*di[1] + si[1]) + pj_ * (dj[0]*dj[1] + sj[1])
    sm[2] = pi_ * (di[0]*di[2] + si[2]) + pj_ * (dj[0]*dj[2] + sj[2])
    sm[3] = pi_ * (di[1]**2 + si[3]) + pj_ * (dj[1]**2 + sj[3]) + EPS_COV
    sm[4] = pi_ * (di[1]*di[2] + si[4]) + pj_ * (dj[1]*dj[2] + sj[4])
    sm[5] = pi_ * (di[2]**2 + si[5]) + pj_ * (dj[2]**2 + sj[5]) + EPS_COV

    # Merged Determinant
    detm = cofactor_expansion(sm)
    detm = max(detm, 1e-30)
    sqrtDetM = detm ** 0.5

    # Merged Opacity
    e = eig3(sm)
    s0 = (max(e[0], 1e-18)) ** 0.5
    s1 = (max(e[1], 1e-18)) ** 0.5
    s2 = (max(e[2], 1e-18)) ** 0.5
    ellipsoidArea = ellipsoid_area(s0, s1, s2)
    am = min(1.0, W / max(ellipsoidArea, 1e-30))

    # Color Terms
    bij = sum(bi[k] * bj[k] for k in range(3))
    bim = pi_ * bni + pj_ * bij
    bjm = pi_ * bij + pj_ * bnj
    bnm = pi_**2 * bni + 2.0 * pi_ * pj_ * bij + pj_**2 * bnj

    # Self-Interaction
    selfI = ai**2 * bni * PI_1_5 * sdi
    selfJ = aj**2 * bnj * PI_1_5 * sdj
    selfM = am**2 * bnm * PI_1_5 * sqrtDetM

    # Cross-Gaussian Products
    cIJ = crossG(sdi, sdj, [si[k]+sj[k] for k in range(6)], [mui[k]-muj[k] for k in range(3)])
    cIM = crossG(sdi, sqrtDetM, [si[k]+sm[k] for k in range(6)], di)
    cJM = crossG(sdj, sqrtDetM, [sj[k]+sm[k] for k in range(6)], dj)

    # Total Error
    E = selfI + selfJ + selfM + 2.0 * ai * aj * bij * cIJ - 2.0 * ai * am * bim * cIM - 2.0 * aj * am * bjm * cJM

    # Final Cost
    dc2 = bni + bnj - 2.0 * bij
    dc2 = max(dc2, 0.0)
    
    cost_val = max(E, 0.0)
    cost_val += COLOR_WEIGHT * max(dc2, 0.0)
    
    costs[bid] = cost_val

# Standard math helpers
def cofactor_expansion(sm):
    # Determinant of 3x3 symmetric matrix stored as [xx, xy, xz, yy, yz, zz]
    return sm[0]*(sm[3]*sm[5] - sm[4]**2) - sm[1]*(sm[1]*sm[5] - sm[2]*sm[4]) + sm[2]*(sm[1]*sm[4] - sm[2]*sm[3])

def eig3(sm):
    # Standard 3x3 symmetric eigenvalue solver (e.g., Jacobi or analytical cubic)
    # Sources do not give implementation [G]
    pass 

def ellipsoid_area(s0, s1, s2):
    # Approximate surface area of ellipsoid
    return 4.0 * 3.141592653589793 * ((s0*s1 + s0*s2 + s1*s2) / 3.0) ** 0.5

def crossG(sigma1, sigma2, cov_sum, delta):
    # Integral of product of two Gaussians
    # Sources do not give implementation [G]
    pass
```

### Edge Cases and Pitfalls
*   **Empty Slots**: If a neighbor row index is `SENTINEL` (`0xFFFFFFFF`), the cost is set to `0.0` and the thread returns early. This prevents reading invalid memory [S1].
*   **Float Noise**: Negative values resulting from squared norm calculations (e.g., `dc2`) are clamped to `0.0` to handle floating-point precision errors [S1].
*   **NaN/Inf**: These are preserved in the calculation to allow the host to detect and fail loudly on degenerate input data [S1].
*   **Memory Limits**: WebGPU has a maximum storage buffer binding size (typically ~2 GB) [S1]. To avoid driver-side errors, data is processed in batches (`slotsPerBatch`) rather than uploading the full `N·k` slot list at once [S1]. The host must check `maxStorageBufferBindingSize` before buffer creation [S1].

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of slots, as each thread processes one slot independently [S1]. The batching overhead is $O(N / slotsPerBatch)$ dispatches [S1].
*   **Memory Complexity**: $O(N)$ for the splat data buffer [S1]. The auxiliary buffers (`nbRowBuf`, `outBuf`) are sized based on `slotsPerBatch`, not total $N$, keeping peak GPU memory usage constant regardless of scene size [S1].
*   **Performance**: Performance is limited by the WebGPU workgroup limit (65,535 workgroups per dimension), necessitating the batching strategy [S1].
*   **Strengths**: Efficiently handles large-scale Gaussian splat datasets by offloading the expensive merge-cost calculation to the GPU while managing memory constraints through batching [S1].
*   **Limitations**: Requires WebGPU support. The batching introduces some host-GPU synchronization overhead for reading/writing buffers [S1].

## Background
`GpuEdgeCost` is part of the `splat-transform` project by PlayCanvas, implemented as a WebGPU compute shader to optimize 3D Gaussian Splatting data structures [S1]. It mirrors the logic of the CPU `computeEdgeCost` function, providing a high-performance alternative for differentiable inverse volume rendering tasks [S1].

## Sources
[S1] playcanvas/splat-transform, https://github.com/playcanvas/splat-transform, fetched 2026-10-27
