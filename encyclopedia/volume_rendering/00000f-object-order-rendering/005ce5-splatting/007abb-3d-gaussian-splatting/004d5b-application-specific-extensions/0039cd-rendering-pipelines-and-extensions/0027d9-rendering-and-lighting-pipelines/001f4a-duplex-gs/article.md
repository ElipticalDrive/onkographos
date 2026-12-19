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
def duplex_gs_render(cells, camera_params):
    # Layer I: Cell Proxy Rasterization
    visible_cells = assign_to_tiles(cells, camera_params)
    sorted_cells = radix_sort(visible_cells, key=depth_from_camera)
    
    final_color = 0.0
    weight_sum = 0.0
    
    for cell in sorted_cells:
        # Early termination check
        if cell.transmittance < EPSILON:
            break
            
        # Decode K neural Gaussians from cell feature f_n
        gaussians = []
        for k in range(K):
            # Compute center
            center = cell.x + cell.offset_pos[k] * cell.scale
            
            # Decode attributes via shared MLPs
            opacity = tanh(MLP_sigma(cell.f, camera_params.delta, camera_params.r))
            color = MLP_c(cell.f, camera_params.delta, camera_params.d)
            scale_ratio = sigmoid(MLP_s(cell.f, camera_params.delta, camera_params.d))
            quat = MLP_q(cell.f, camera_params.delta, camera_params.d)
            
            # Clamp scale ratio to keep Gaussian inside cell
            scale_ratio = min(scale_ratio, 1.0 - norm(cell.offset_pos[k]))
            scale = scale_ratio * cell.scale
            
            gaussians.append(Gaussian(center, scale, quat, opacity, color))
            
        # Update cell quaternion from decoded Gaussians
        cell.quat = normalize(sum(g.quat * g.opacity for g in gaussians))
        
        # Compute cell-level transmittance from preceding cells
        T_cell = 1.0
        for prev_cell in sorted_cells[:sorted_cells.index(cell)]:
            for g_prev in prev_cell.gaussians:
                T_cell *= (1.0 - prev_cell.calibration_scalar * g_prev.opacity)
        
        # Compute cell weight for WSR
        w_n = cell.calibration_scalar * T_cell
        
        # Aggregate Gaussians within cell using WSR
        cell_contribution = sum(g.opacity * g.color for g in gaussians)
        
        final_color += w_n * cell_contribution
        weight_sum += w_n * sum(g.opacity for g in gaussians)
        
    return final_color / weight_sum
```

**Parameters:**
*   $K$: Predefined number of neural Gaussians emitted per anchor/cell [S1].
*   $v_n$: Learnable calibration scalar for cell $n$, parameterized using spherical harmonic coefficients to capture directional variation [S1]. It addresses ambiguity from non-uniform spatial distribution and inter-cell overlaps [S1].
*   $\epsilon$: Predefined threshold for early termination [S1]. Cell-level blending halts when $T_n^{\text{cell}} < \epsilon$ [S1].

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
*   **When Not to Use:** If the overhead of managing the dual hierarchy and decoding MLPs is prohibitive, or if the scene is simple enough that standard alpha-blending with sorting is sufficient and fast enough [S1].

## Background
Duplex-GS was introduced in a work submitted to the IEEE for possible publication [S1]. It builds upon 3D Gaussian Splatting and neural Gaussian frameworks like Scaffold-GS, which use anchors to emit neural Gaussians [S1]. It addresses limitations of existing Order-Independent Transparency (OIT) methods for Gaussian Splatting, which suffer from transparency artifacts and lack of early termination due to the absence of physical constraints [S1].

## Sources
[S1] Duplex-GS: Proxy-Guided Weighted Blending for Real-Time Order-Independent Gaussian Splatting, https://doi.org/10.1109/tcsvt.2026.3666188, fetched 2026-10-30
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
