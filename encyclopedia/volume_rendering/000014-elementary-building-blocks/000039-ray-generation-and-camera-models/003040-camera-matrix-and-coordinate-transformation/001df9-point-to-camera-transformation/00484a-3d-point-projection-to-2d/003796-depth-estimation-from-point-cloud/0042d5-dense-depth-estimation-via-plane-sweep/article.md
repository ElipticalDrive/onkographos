# Dense Depth Estimation via Plane Sweep

Also called: GPU Plane Sweep Depth Estimation, Live Image Capturing and Dense Depth Estimation (Woetzel and Koch), WoeKoch04, Woetzel and Koch

## Overview
Dense Depth Estimation via Plane Sweep reconstructs dense depth maps from multiple calibrated views by sweeping virtual depth planes and evaluating photo-consistency on the GPU [S1, unofficial]. It combines rendering and reconstruction into a single step without producing an explicit volume [S1, unofficial].

## How it works
**Inputs:** $N$ calibrated images with known camera intrinsics and extrinsics [G].
**Outputs:** Dense depth maps for each input view [S1, unofficial].

**Data Structures:**
- `cost_volume`: 3D array of size $H \times W \times D$, where $H$ and $W$ are image dimensions and $D$ is the number of discrete depth planes. Each entry $(y, x, i)$ stores the accumulated photo-consistency cost for pixel $(x, y)$ at depth plane $i$ [G].

**Steps:**
1. Initialize `cost_volume` with infinity [G].
2. For each discrete depth plane $z_i$ in the depth range $[z_{min}, z_{max}]$:
   a. For each reference view $v$, back-project pixel $(x, y)$ at depth $z_i$ to a 3D point $P$ [G].
   b. Project $P$ into all other $N-1$ camera views [G].
   c. Sample image intensities at the projected 2D coordinates and compute a photo-consistency metric [G].
   d. Accumulate the metric into `cost_volume[y, x, i]` [G].
3. Apply a silhouette/background test to identify occlusions, but compute photo-consistency on each fragment regardless of the test result [S1, unofficial].
4. For each pixel $(x, y)$, select the depth plane index $i^*$ that minimizes `cost_volume[y, x, :]` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plane_sweep_depth(images, cameras, depth_planes):
    H, W = images[0].shape[:2]
    D = len(depth_planes)
    cost_volume = [[[float('inf')] * D for _ in range(W)] for _ in range(H)]
    for i, z in enumerate(depth_planes):
        for v in range(len(images)):
            K_v, Rt_v = cameras[v]
            for x in range(W):
                for y in range(H):
                    uv1 = np.array([x, y, 1.0])
                    P_cam = uv1 * z
                    P_world = Rt_v @ np.append(P_cam, 1.0)
                    cost = 0.0
                    for j in range(len(images)):
                        if j == v: continue
                        K_j, Rt_j = cameras[j]
                        P_cam_j = np.linalg.inv(Rt_j) @ np.append(P_world, 1.0)
                        P_cam_j = P_cam_j[:3] / P_cam_j[2]
                        p_j = K_j @ P_cam_j
                        px, py = int(p_j[0]), int(p_j[1])
                        if 0 <= px < W and 0 <= py < H:
                            cost += abs(images[v][y, x] - images[j][py, px])
                    cost_volume[y][x][i] = cost
    depth_map = [[[np.argmin(cost_volume[y][x])] for x in range(W)] for y in range(H)]
    return depth_map
```

**Formulas:**
- Projection of 3D point $P$ to 2D pixel $p'$ in view $j$: $p' = K_j [R_j | t_j] P$, where $K_j$ is the intrinsic matrix and $[R_j | t_j]$ is the extrinsic matrix [G].
- Photo-consistency cost $C(x, y, i)$: $C(x, y, i) = \sum_{j \neq v} |I_v(x, y) - I_j(x'_j, y'_j)|$, where $I$ denotes image intensity and the absolute difference denotes Sum of Absolute Differences (SAD) [G].

**Parameters:**
- Depth range $[z_{min}, z_{max}]$: Not given in the sources. [G]
- Number of depth planes $D$: Not given in the sources. [G]
- Photo-consistency metric: Not given in the sources. [G]

**Edge Cases:**
- **Occlusions:** Points visible in one view may be occluded in others. The silhouette/background test handles visibility, but photo-consistency is computed regardless [S1, unofficial].
- **Textureless Regions:** Low texture leads to ambiguous costs [G].
- **Precision:** Floating-point precision in projection can cause jitter [G].

## Subtopics

### [Binocular Depth Estimation (Stereo Matching)](15014-binocular-depth-estimation-stereo-matching.md)
Binocular depth estimation estimates scene depth from a pair of stereo-aligned images by computing pixel-wise correspondences [G]. It solves the problem of generating dense depth profiles from sparse or rendered views, serving as a geometric prior for downstream reconstruction tasks like meshing or NeRF optimization [G]. Unlike monocular methods that infer depth from a single image, this approach leverages geometric consistency between two viewpoints [G].

## Operating characteristics
- **Time Complexity:** $O(H \cdot W \cdot D \cdot N)$, where $H, W$ are image dimensions, $D$ is depth planes, and $N$ is number of views [G].
- **Memory Complexity:** $O(H \cdot W \cdot D)$ for the cost volume [G].
- **Performance:** Up to 20 frames per second on GPU hardware [S1, unofficial].
- **Strengths:** Real-time capability, dense output, GPU acceleration [S1, unofficial].
- **Limitations:** Limited to small number of views (e.g., 4) [S1, unofficial]. Sensitive to calibration errors [G].

## Background
Proposed by Woetzel and Koch in 2004 [WoeKoch04], this method was designed for live image capturing and dense depth estimation [S1, unofficial]. It runs almost entirely on the GPU, leaving the CPU free for other tasks [S1, unofficial]. It combines rendering and reconstruction into a single step without producing an explicit volume [S1, unofficial].

## Sources
[S1] Accelerated volumetric reconstruction from uncalibrated camera views, http://doras.dcu.ie/157/, fetched 2026-10-26 (unofficial)
