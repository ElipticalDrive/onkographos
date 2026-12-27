# Duplex-GS
## Overview
Duplex-GS is a dual-hierarchy rendering framework for 3D Gaussian Splatting that combines alpha-blending with a reformulated Weighted-Sum Rendering (WSR) to achieve real-time, order-independent transparency without popping or transparency artifacts [S1]. It replaces point-based anchors with ellipsoidal proxy cells to organize Gaussians spatially, enabling efficient cell-level rasterization and coarse sorting, while using a physically grounded WSR strategy to blend Gaussians within cells in an order-independent manner [S1]. Unlike vanilla OIT-based Gaussian Splatting which lacks physical constraints and causes transparency artifacts, Duplex-GS reintroduces physical constraints via cell-level transmittance decay, eliminating transparency artifacts and enabling early termination [S1]. It differs from Sort-free Gaussian Splatting by using cell-level sorting to compute a physically grounded transmittance that decays rapidly upon encountering opaque objects, rather than using linear depth decay [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of ellipsoidal cells (proxies) initialized from Structure-from-Motion (SfM) points, each associated with a latent feature vector and a predefined number $K$ of neural Gaussians [S1]. Camera parameters including viewing direction $\mathbf{d}_n$ and viewing distance $\delta_n$ [S1].
*   **Output:** Final rendered image color $\mathcal{C}$ [S1].

**Data Structures:**
*   **Cell $n$:**
    *   Position $x_n \in \mathbb{R}^3$ [S1].
    *   Scale $S_n \in \mathbb{R}^3$ [S1].
    *   Quaternion $Q_n \in \mathbb{R}^4$ (normalized) [S1].
    *   Calibration scalar $v_n$ (parameterized by spherical harmonic coefficients for directional variation) [S1].
    *   Latent feature vector $f_n$ [S1].
*   **Neural Gaussian $k$ within Cell $n$:**
    *   Center $\mu_{n,k}$ [S1].
    *   Opacity $\sigma_{n,k}$ [S1].
    *   Color $\mathcal{C}_{n,k}$ [S1].
    *   Scale $s_{n,k}$ [S1].
    *   Quaternion $\mathbf{q}_{n,k}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Dict, Tuple

# Standard math/vector operations [G]
def tanh(x: float) -> float: return math.tanh(x)
def sigmoid(x: float) -> float: return 1.0 / (1.0 + math.exp(-x))
def norm(v: List[float]) -> float: return math.sqrt(sum(x*x for x in v))
def normalize(v: List[float]) -> List[float]: 
    n = norm(v)
    return [x/n for x in v] if n > 1e-8 else [0.0, 0.0, 0.0, 1.0]
def vec_add(a: List[float], b: List[float]) -> List[float]: return [x+y for x,y in zip(a,b)]
def vec_scale(v: List[float], s: float) -> List[float]: return [x*s for x in v]
def vec_mul(a: List[float], b: List[float]) -> List[float]: return [x*y for x,y in zip(a,b)]

# Shared scene-wise MLPs decoding Gaussian attributes from cell features [S1]
def MLP_sigma(f: List[float], delta: float, r: List[float]) -> List[float]: ...
def MLP_c(f: List[float], delta: float, d: List[float]) -> List[float]: ...
def MLP_s(f: List[float], delta: float, d: List[float]) -> List[float]: ...
def MLP_q(f: List[float], delta: float, d: List[float]) -> List[float]: ...

def intersects_tile(cell: Dict, camera: Dict) -> bool:
    # Standard axis-aligned bounding box test against tile bounds [G]
    return True 

def depth_from_camera(cell: Dict, camera: Dict) -> float:
    # Standard camera-space depth projection [G]
    return 0.0 

def duplex_gs_render(cells: List[Dict], camera: Dict, epsilon: float, K: int) -> List[float]:
    # Layer I: Cell Proxy Rasterization
    visible_cells = [c for c in cells if intersects_tile(c, camera)]
    sorted_cells = sorted(visible_cells, key=lambda c: depth_from_camera(c, camera))

    final_color = [0.0, 0.0, 0.0]
    weight_sum = 0.0
    current_transmittance = 1.0

    for cell in sorted_cells:
        # Early termination check
        if current_transmittance < epsilon:
            break

        # Decode K neural Gaussians from cell feature f_n
        gaussians = []
        for k in range(K):
            # Compute center: mu_{n,k} = x_n + O_{n,k}^{pos} * S_n
            center = vec_add(cell['x'], vec_scale(cell['offset_pos'][k], cell['scale']))

            # Decode attributes via shared MLPs
            opacity = tanh(MLP_sigma(cell['f'], camera['delta'], camera['r']))
            color = MLP_c(cell['f'], camera['delta'], camera['d'])
            scale_ratio = sigmoid(MLP_s(cell['f'], camera['delta'], camera['d']))
            quat = MLP_q(cell['f'], camera['delta'], camera['d'])

            # Clamp scale ratio to keep Gaussian inside cell: O^{scale} = min(O^{scale}, 1 - ||O^{pos}||)
            scale_ratio = min(scale_ratio, 1.0 - norm(cell['offset_pos'][k]))
            scale = scale_ratio * cell['scale']

            gaussians.append({'center': center, 'scale': scale, 'quat': quat, 'opacity': opacity, 'color': color})

        # Update cell quaternion from decoded Gaussians: Q_n = norm(sum q_{n,k} * sigma_{n,k})
        weighted_quat_sum = [0.0, 0.0, 0.0, 0.0]
        for g in gaussians:
            weighted_quat_sum = vec_add(weighted_quat_sum, vec_mul(g['quat'], g['opacity']))
        cell['quat'] = normalize(weighted_quat_sum)

        # Compute cell-level transmittance from preceding cells
        # T_n^{cell} = product_{i=1}^{n-1} product_{k=1}^{K} (1 - v_i * alpha_{i,k})
        # Implemented as a running product for efficiency
        for prev_cell in sorted_cells[:sorted_cells.index(cell)]:
            for g_prev in prev_cell['gaussians']:
                current_transmittance *= (1.0 - prev_cell['calibration_scalar'] * g_prev['opacity'])

        # Compute cell weight for WSR: w_n = v_n * T_n^{cell}
        w_n = cell['calibration_scalar'] * current_transmittance

        # Aggregate Gaussians within cell using WSR
        cell_contribution = [0.0, 0.0, 0.0]
        cell_opacity_sum = 0.0
        for g in gaussians:
            cell_contribution = vec_add(cell_contribution, vec_scale(g['color'], g['opacity']))
            cell_opacity_sum += g['opacity']

        final_color = vec_add(final_color, vec_scale(cell_contribution, w_n))
        weight_sum += w_n * cell_opacity_sum

        # Store decoded gaussians for next cells' transmittance calculation
        cell['gaussians'] = gaussians

    return [c / weight_sum for c in final_color]
```

**Formulas:**
*   Gaussian center: $\mu_{n,k} = x_n + \mathcal{O}_{n,k}^{\text{pos}} \cdot S_n$, where $n$ indexes cells, $k$ indexes neural Gaussians per cell, $x_n$ is the cell center, $\mu_{n,k}$ is the neural Gaussian center, $\mathcal{O}_{n,k}^{\text{pos}}$ is the learned offset, and $S_n$ is the cell scaling factor [S1].
*   Opacity: $\{\sigma_{n,1}, \dots, \sigma_{n,K}\} = F_\sigma(\mathbf{f}_n, \delta_n, \mathbf{r}_n)$, decoded via a scene-wise MLP $F_\sigma$ activated by Tanh, where $\delta_n$ is viewing distance and $\mathbf{r}_n$ is viewing direction [S1].
*   Color: $\{c^{n,1}, \dots, c^{n,K}\} = F_c(f_n, \delta_n, d_n)$, decoded via MLP $F_c$ [S1].
*   Scale state: $\{\mathcal{O}_{n,1}^{\text{state}}, \dots, \mathcal{O}_{n,K}^{\text{state}}\} = F_s(f_n, \delta_n, d_n)$, decoded via MLP $F_s$ activated by sigmoid [S1].
*   Quaternion: $\{\mathbf{q}_{n,1}, \dots, \mathbf{q}_{n,K}\} = F_q(f_n, \delta_n, d_n)$, decoded via MLP $F_q$ [S1].
*   Gaussian scale: $s_{n,k} = \mathcal{O}_{n,k}^{\text{scale}} \cdot S_n$, derived from cell scale $S_n$ and decoded scale ratio [S1].
*   Cell quaternion: $Q_n = \text{norm}\left(\sum_{k=1}^K q_{n,k} \cdot \sigma_{n,k}\right)$, updated as the normalized weighted average of associated Gaussians' orientations [S1].
*   Scale ratio clamping: $\mathcal{O}_{n,k}^{\text{scale}} = \min \left( \mathcal{O}_{n,k}^{\text{scale}}, 1 - \|\mathcal{O}_{n,k}^{\text{pos}}\| \right)$, ensuring Gaussian regions stay inside the cell [S1].
*   Cell-level transmittance: $T_n^{\text{cell}} = \prod_{i=1}^{n-1} \prod_{k=1}^{K} (1 - v_i \cdot \alpha_{i,k})$, computed from sorted preceding cells, where $v_i$ is a learnable calibration scalar and $\alpha_{i,k}$ is the opacity of the $k$-th Gaussian in cell $i$ [S1].
*   Cell weight: $w_n = v_n \cdot T_n^{\text{cell}}$ [S1].
*   Final rendered color: $\mathcal{C} = \frac{\sum_{n=1}^N w_n \sum_{k=1}^K \alpha_{n,k} \mathcal{C}_{n,k}}{\sum_{n=1}^N w_n \sum_{k=1}^K \alpha_{n,k}}$, where $\mathcal{C}_{n,k}$ is the color of the $k$-th Gaussian in cell $n$ [S1].

**Parameters:**
*   $K$: The predefined number of neural Gaussians emitted per anchor/cell [S1].
*   $v_n$: Learnable calibration scalar for cell $n$, parameterized using spherical harmonic coefficients to capture directional variation. It addresses ambiguity from non-uniform spatial distribution and inter-cell overlaps [S1].
*   $\epsilon$: Predefined threshold for early termination. Cell-level blending halts when $T_n^{\text{cell}} < \epsilon$ [S1].

**Edge Cases and Pitfalls:**
*   **Order Confusion:** Overlap among cells can cause order confusion [S1]. This is addressed by the calibration scalar $v_n$ and the physically grounded transmittance model [S1].
*   **Transparency Artifacts:** Vanilla OIT-based Gaussian Splatting suffers from transparency artifacts and lack of early termination [S1]. Duplex-GS handles this by ensuring transmittance decays rapidly for opaque objects and allowing early termination when $T_n^{\text{cell}} < \epsilon$ [S1].
*   **Gaussian Containment:** Gaussians must remain within their cells to ensure the cell proxy effectively guides blending [S1]. The clamping of $\mathcal{O}_{n,k}^{\text{scale}}$ ensures this [S1].

## Subtopics

### AAA-Gaussians
A method that eliminates sorting analytically by pre-integrating the alpha blending equation to compute an equivalent order-independent transparency through a rational polynomial approximation of the visibility term, suppressing popping artifacts without per-pixel depth sorting [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces sorting overhead significantly by sorting cells instead of individual Gaussians [S1]. The number of cells is orders of magnitude smaller than the number of Gaussians, leading to substantial reductions in memory consumption and computational overhead for rasterization [S1]. Early termination further accelerates rendering by halting cell processing when transmittance is sufficiently low [S1].
*   **Memory Complexity:** Lower than global Gaussian sorting due to the reduced number of primitives (cells) being sorted and managed [S1].
*   **Measured Performance:** Enables real-time order-independent Gaussian Splatting [S1].
*   **Strengths:** Eliminates popping artifacts (order-independence within cells) and transparency artifacts (physical transmittance decay) [S1]. Enables early termination for efficiency [S1]. Reduces sorting overhead [S1].
*   **Limitations:** Requires maintaining a dual hierarchy (cells and Gaussians) and additional MLPs for decoding Gaussian attributes from cell features [S1]. The calibration scalar $v_n$ adds learnable parameters [S1].
*   **When to Use:** When real-time performance is required, and artifacts from sorting (popping) or lack of physical constraints (transparency) are problematic [S1]. Suitable for scenes with significant transparency or complex occlusion where early termination provides benefits [S1].

## Background
Duplex-GS was introduced in a work submitted to the IEEE for possible publication [S1]. It builds upon 3D Gaussian Splatting and neural Gaussian frameworks like Scaffold-GS, which use anchors to emit neural Gaussians [S1]. It addresses limitations of existing Order-Independent Transparency (OIT) methods for Gaussian Splatting, which suffer from transparency artifacts and lack of early termination due to the absence of physical constraints [S1].

## Sources
[S1] Duplex-GS: Proxy-Guided Weighted Blending for Real-Time Order-Independent Gaussian Splatting, https://doi.org/10.1109/tcsvt.2026.3666188, fetched 2026-10-30
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
