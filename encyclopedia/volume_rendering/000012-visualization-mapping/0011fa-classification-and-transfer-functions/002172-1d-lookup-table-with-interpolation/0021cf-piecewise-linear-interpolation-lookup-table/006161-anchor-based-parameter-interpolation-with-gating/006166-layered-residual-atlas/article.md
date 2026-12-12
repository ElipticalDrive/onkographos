# Layered Residual Atlas

## Overview
The Layered Residual Atlas is an encoding scheme for anchor-based parameter interpolation in 3D Gaussian Splatting that stores anchor changes relative to a full reference model, organized by member layer and parameter field [S1, unofficial]. It solves the problem of efficiently storing and decoding specific anchor endpoints by decomposing the parameter space into layers of newly introduced members and applying orthogonal transforms to share residual bases across anchors [S1, unofficial]. Unlike standard anchor storage which might duplicate full parameter sets, this method leverages the fact that most parameters are shared with the full model, storing only the residuals for members present at specific anchors [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of anchors $K_0, K_1, \dots, K_M$ where $K_0=0$ and $K_M=N$ (Full), the full parameter matrix $\Theta_N$ ordered by global member sequence, and the parameter matrices $\Theta_{K_j}$ for each anchor [S1, unofficial].
*   **Output:** A compressed residual atlas containing shared bases, anchor coefficients, and metadata, allowing reconstruction of any anchor endpoint $\Theta_{K_j}$ [S1, unofficial].

**Data Structures**
1.  **Layer Definition:** Members are grouped into layers $s$ based on their first appearance at an anchor [S1, unofficial].
2.  **Residual Matrix ($D_{sf}$):** For each field $f$ and layer $s < M$, a matrix where rows correspond to anchors $K_s \dots K_{M-1}$ and columns correspond to member components in layer $s$ [S1, unofficial].
3.  **Bases ($B_{sf}$) and Coefficients ($C_{sf}$):** Result of an orthogonal transform on $D_{sf}$. $B_{sf}$ contains shared residual bases (rows are bases), and $C_{sf}$ contains anchor coefficients (rows are coefficients) [S1, unofficial].
4.  **SH Approximation:** For higher-order spherical harmonic (SH) coefficients, a Gaussian-by-channel matrix is approximated along the channel axis, yielding per-Gaussian coefficients and a shared channel basis [S1, unofficial].
5.  **Precision:** Anchor coefficients, channel bases, and quantization scales use half precision (FP16) [S1, unofficial]. Bases and other fields are block-quantized [S1, unofficial].

**Steps**
1.  **Define Layers:** Identify the set of members $B_s$ first present at anchor $K_s$:
    $$ B_s = S(K_s) \setminus S(K_{s-1}) $$
    where $S(K)$ is the set of members present at anchor $K$, $K_0=0$, and $S(K_0)=\emptyset$ [S1, unofficial].
2.  **Compute Residuals:** For each anchor $K_j$ ($j < M$), compute the residual $\Delta_j$ relative to the full model $\Theta_N$:
    $$ \Theta_{K_j} = \Theta_N [1 : K_j] + \Delta_j $$
    The full anchor ($K_M$) has zero residual and requires no additional state [S1, unofficial]. Members present only at the Full anchor require no residual storage [S1, unofficial].
3.  **Stack Residuals:** For each field $f$ and layer $s < M$, flatten and stack the residuals $\Delta_j$ for all anchors $K_j$ where $j \ge s$ to form the matrix $D_{sf}$. The rows of $D_{sf}$ are anchors, and columns are member components [S1, unofficial].
4.  **Orthogonal Transform:** Apply an orthogonal transform to $D_{sf}$ to obtain shared bases and coefficients:
    $$ D_{sf} = C_{sf} B_{sf} $$
    Rows of $B_{sf}$ are the shared residual bases, and rows of $C_{sf}$ are the anchor coefficients [S1, unofficial].
5.  **SH Compression:** For higher-order SH coefficients, approximate the Gaussian-by-channel matrix along the channel axis. This saves per-Gaussian coefficients and a shared channel basis that reconstructs every channel [S1, unofficial].
6.  **Quantization:** Block-quantize the coefficients and other fields' bases. Use half precision for anchor coefficients, channel bases, and quantization scales [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_layered_residual_atlas(full_model_theta, anchor_params, anchors):
    """
    full_model_theta: NxP matrix of full model parameters (N members, P params)
    anchor_params: list of Kj x P matrices for each anchor Kj
    anchors: list of anchor indices [K0, K1, ..., KM]
    """
    N = len(full_model_theta)
    M = len(anchors)
    atlas = {}
    
    # Step 1: Define Layers
    layers = []
    for s in range(M):
        Ks = anchors[s]
        Ks_prev = anchors[s-1] if s > 0 else 0
        # Members first present at anchor Ks
        layers.append(set(range(Ks_prev, Ks)))
        
    # Step 2 & 3: Compute and Stack Residuals
    for s in range(M - 1): # s < M
        layer_members = layers[s]
        if not layer_members:
            continue
            
        D_sf = []
        for j in range(s, M - 1): # anchors from Ks through KM-1
            Kj = anchors[j]
            # Residual Delta_j = Theta_Kj - Theta_N[1:Kj]
            # Extract rows corresponding to layer_members
            member_indices = list(layer_members)
            delta_j_layer = anchor_params[j][member_indices, :] - full_model_theta[member_indices, :]
            D_sf.append(delta_j_layer)
            
        if not D_sf:
            continue
            
        # Stack into matrix: rows are anchors, columns are member components
        D_sf = np.vstack(D_sf)
        
        # Step 4: Orthogonal Transform
        # D_sf = C_sf B_sf
        # Apply orthogonal transform (e.g., truncated SVD) along the state dimension
        U, S, Vt = np.linalg.svd(D_sf, full_matrices=False)
        # Rank R is specified in the source's appendix [G]
        R = min(len(S), get_rank_from_appendix(s)) 
        B_sf = Vt[:R, :]
        C_sf = (U[:, :R] * S[:R])
        
        atlas[(s, 'B')] = B_sf
        atlas[(s, 'C')] = C_sf
        
    return atlas

def decode_anchor(atlas, full_model_theta, anchor_index, anchors):
    """
    Reconstruct the parameter matrix for a specific anchor.
    """
    K = anchors[anchor_index]
    reconstructed_theta = np.zeros_like(full_model_theta)
    
    # Copy full model up to anchor index
    reconstructed_theta[:K, :] = full_model_theta[:K, :]
    
    # Add residuals from contributing layers
    for s in range(anchor_index): # Layers s < anchor_index
        B_sf = atlas[(s, 'B')]
        C_sf = atlas[(s, 'C')]
        
        # Retrieve coefficients for the current anchor index j
        # C_sf rows correspond to anchors j >= s in order
        j_offset = s
        C_j = C_sf[j_offset, :, :]
        
        # Reconstruct residual for this anchor: Delta_j_layer = C_j @ B_sf
        delta_j_layer = C_j @ B_sf
        
        # Add to reconstructed_theta at the correct member indices
        layer_members = list(atlas.get((s, 'members'), set()))
        reconstructed_theta[layer_members, :] += delta_j_layer
        
    return reconstructed_theta
```

**Parameters**
*   **Anchor Schedule:** The sequence of anchors $K_j$. The sum of anchor indices $\sum_{j<M} K_j \approx 1.023N$, meaning the valid raw parameters of all non-full anchors approach one full parameter tensor before encoding [S1, unofficial].
*   **Precision:** Half precision (FP16) for anchor coefficients, channel bases, and quantization scales [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Full Anchor:** The full anchor has zero residual and requires no additional state in the atlas [S1, unofficial].
*   **Members Only at Full:** Members present only at the Full anchor require no residual storage [S1, unofficial].
*   **Precision:** Calibration uses FP16 residual anchor states; deployment restores compressed endpoints with the same exponents [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The anchor schedule bounds the state to encode such that $\sum_{j<M} K_j \approx 1.023N$, meaning the valid raw parameters of all non-full anchors approach one full parameter tensor before encoding [S1, unofficial]. The encoding reduces storage via shared bases and quantization [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Allows decoding of neighboring endpoints efficiently by storing only residuals relative to a full model. Shared bases reduce storage for higher-order SH coefficients [S1, unofficial].
*   **Limitations:** Encoding error is incurred for anchor requests, but no interval state-estimation error [S1, unofficial].
*   **When to Use:** When continuous budget adaptation is required in 3D Gaussian Splatting, and efficient storage of multiple anchor states is needed [S1, unofficial].
*   **When Not to Use:** When only a single anchor (e.g., the full model) is needed, as the full anchor has zero residual and requires no additional state [S1, unofficial].

## Background
The Layered Residual Atlas was introduced in "ParetoGS: High-Quality Continuous-Budget 3D Gaussian Splatting with Sparse Adapted Anchors" [S1, unofficial]. It is part of the ParetoGS method, which uses sparse adapted anchors to manage the trade-off between quality and budget in 3D Gaussian Splatting [S1, unofficial]. The method builds on anchor-based parameter interpolation with gating [18367-anchor-based-parameter-interpolation-with-gating.md] [S1, unofficial].

## Sources
[S1] ParetoGS: High-Quality Continuous-Budget 3D Gaussian Splatting with Sparse Adapted Anchors, https://arxiv.org/abs/2610.34235, fetched 2026-10-29 (unofficial)
