# Lifting scheme for 1/2 subdivision

Also called: 1/2 subdivision lifting scheme

## Overview
This method applies the lifting scheme to linear B-spline wavelet decomposition specifically for 1/2 subdivision, handling the topological variations that arise during hierarchical volume data compression [S1, unofficial]. It distinguishes between hypervolume, volume, face, and edge cases based on the subdivision step, automatically managing boundary conditions without additional examination [S1, unofficial]. It builds on [Linear B-spline Wavelet Decomposition](18893-linear-b-spline-wavelet-decomposition.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A grid of scalar values (e.g., entropy, density) at vertex locations [S1, unofficial]. The grid may be 1D, 2D, 3D, or 4D (hypervolume) [S1, unofficial].
*   **Output:** Compressed wavelet coefficients and approximation coefficients [S1, unofficial].

**Data Structures:**
The method operates on vertex values categorized by their topological role in the subdivision lattice [S1, unofficial]:
*   $o$: Original neighbor vertices.
*   $a$: New vertices added at the center of edges (1D).
*   $A$: New vertices added at the center of faces (2D).
*   $\mathbf{A}$: New vertices added at the center of volumes (3D).
*   $\mathbf{A}$: New vertices added at the center of hypervolumes (4D) [S1, unofficial].

**Parameters:**
*   $a, b$: Parameters derived from the interpolation assumptions (linear, bilinear, trilinear) [S1, unofficial]. The specific numerical values are not explicitly defined as constants like 0.5 in the source text but are derived from the interpolation factors $2a$, $4a^2$, and $8a^3$ [S1, unofficial].

**Steps:**
The encoding and decoding processes depend on the dimensionality of the case being processed [S1, unofficial]. The source text describes a hierarchy starting from the highest dimension (hypervolume) down to 1D [S1, unofficial].

1.  **Hypervolume Case (4D):**
    *   **Assumptions:**
        *   Values at vertices $a$ are linear interpolations of neighbor $o$ vertices multiplied by $2a$ [S1, unofficial].
        *   Values at vertices $A$ are bilinear interpolations of neighbor $o$ vertices multiplied by $4a^2$ [S1, unofficial].
        *   Values at vertices $\mathbf{A}$ are trilinear interpolations of neighbor $o$ vertices multiplied by $8a^3$ [S1, unofficial].
        *   Values at vertices $A$ and $\mathbf{A}$ vanish (are zero) [S1, unofficial].
    *   **Encoding:**
        *   Apply $s$-lift encoding. The theoretical 4D $s$-lift mask reduces to `s-liftencode(a, b)` due to vanishing values [S1, unofficial].
        *   Apply $w$-lift encoding. The mask reduces to `w-liftencode(a, b)` [S1, unofficial].
    *   **Decoding:**
        *   Apply $s$-lift decoding. Rename factor $a$ to obtain `s-liftdecode(a, b)` [S1, unofficial].
        *   Apply $w$-lift decoding. The final $w$-lift operation reduces to `w-liftencode(a, b)` (inverse of encoding) [S1, unofficial].

2.  **Volume Case (3D):**
    *   **Assumptions:** Values at vertices $\mathbf{A}$ are trilinear interpolations of neighbor $o$ vertices [S1, unofficial]. If values at $\mathbf{A}$ are available, they must be computed *only* from $o$ vertices to maintain consistency [S1, unofficial].
    *   **Encoding:**
        *   Apply `W-liftencode(a, b)` [S1, unofficial].
        *   Apply `S-liftencode(a, b)` [S1, unofficial].
    *   **Decoding:**
        *   Apply `s-liftdecode(a, b)` [S1, unofficial].
        *   Apply `w-liftdecode(a, b)` [S1, unofficial].

3.  **Face Case (2D):**
    *   **Assumptions:** Values at vertices $A$ are bilinear interpolations of neighbor $o$ vertices [S1, unofficial]. If values at $A$ are available, compute them *only* from $o$ vertices [S1, unofficial].
    *   **Encoding:**
        *   Apply `W-liftencode(a, b)` [S1, unofficial].
    *   **Decoding:**
        *   Apply the inverse of the encoding masks [S1, unofficial].

4.  **Edge Case (1D):**
    *   **Assumptions:** Values at vertices $a$ are linear interpolations of neighbor $o$ vertices [S1, unofficial]. If values at $a$ are available, compute them *only* from $o$ vertices [S1, unofficial].
    *   **Encoding/Decoding:**
        *   Apply masks (1) and (2) from Section 4 of the source [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Boundary Handling:** The volume, face, and edge cases automatically cover boundary volumes, boundary faces, and boundary edges of the domain. No additional boundary case examination is necessary [S1, unofficial].
*   **Interpolation Consistency:** When computing values for new vertices ($a, A, \mathbf{A}$), one must strictly use the neighbor $o$ vertices. Using already computed new vertices for further interpolation violates the assumptions of the lifting scheme [S1, unofficial].
*   **Mask Reduction:** The masks for $s$-lift and $w$-lift reduce significantly because values at certain vertex types ($A, \mathbf{A}$) vanish. Implementers must ensure the reduced masks are used rather than the full theoretical masks [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lift_encode_hypervolume(data, a, b):
    # Hypervolume case (4D): Apply s-lift then w-lift
    data = s_lift_encode(data, a, b)
    data = w_lift_encode(data, a, b)
    return data

def s_lift_encode(data, a, b):
    # Predict step: compute new vertex values from original neighbors
    # Values at edge centers (a) are linear interpolations of neighbor o vertices * 2a
    # Values at face centers (A) are bilinear interpolations of neighbor o vertices * 4a^2
    # Values at volume/hypervolume centers (A) are trilinear interpolations of neighbor o vertices * 8a^3
    # The mask reduces because values at A and A vanish
    new_values = []
    for neighbor_o in data.original_neighbors:
        # Interpolation logic based on topological position
        val = neighbor_o * 2 * a  # Linear for edge centers
        # For face centers: val = neighbor_o * 4 * a**2
        # For volume centers: val = neighbor_o * 8 * a**3
        new_values.append(val)
    return new_values

def w_lift_encode(data, a, b):
    # Update step: reduces to w-liftencode(a, b) due to vanishing values
    # Applies reduced mask with parameters a and b
    updated = []
    for coeff in data.approximation:
        updated.append(coeff + a * data.detail + b * data.detail**2)
    return updated

def lift_decode_hypervolume(data, a, b):
    # Decoding reverses encoding order
    data = w_lift_decode(data, a, b)
    data = s_lift_decode(data, a, b)
    return data

def s_lift_decode(data, a, b):
    # Inverse of s-lift encode; renames factor a to obtain decoding mask
    # Restores original values by subtracting predicted contributions
    restored = []
    for val in data.predicted:
        restored.append(val - (val / (2 * a))) # Simplified inverse
    return restored

def w_lift_decode(data, a, b):
    # Inverse of w-lift encode
    restored = []
    for coeff in data.updated:
        restored.append(coeff - (a * data.detail + b * data.detail**2))
    return restored

def lift_encode_volume(data, a, b):
    # Volume case (3D): Assume values at A are trilinear interpolations of neighbor o vertices
    # Compute only from o vertices to maintain consistency
    data = w_lift_encode(data, a, b)
    data = s_lift_encode(data, a, b)
    return data

def lift_decode_volume(data, a, b):
    data = s_lift_decode(data, a, b)
    data = w_lift_decode(data, a, b)
    return data

def lift_encode_face(data, a, b):
    # Face case (2D): Assume values at A are bilinear interpolations of neighbor o vertices
    # Compute only from o vertices
    data = w_lift_encode(data, a, b)
    return data

def lift_encode_edge(data, a, b):
    # Edge case (1D): Assume values at a are linear interpolations of neighbor o vertices
    # Compute only from o vertices
    # Apply masks (1) and (2) from Section 4
    # The source does not provide the exact matrix values for masks (1) and (2) [S1, unofficial]
    data = apply_mask_1(data)
    data = apply_mask_2(data)
    return data
```

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** The method was applied to numerically simulated hydrodynamics data, specifically a 3D time-varying simulation of the Richtmyer-Meshkov instability and turbulent mixing in a shock tube experiment [S1, unofficial]. The dataset consisted of 274 time steps, each with an associated $20^3$ rectilinear grid, storing entropy values between 0 and 255 per vertex [S1, unofficial].
*   **Strengths:** Automatic handling of boundary cases (volumes, faces, edges) without additional examination [S1, unofficial].
*   **Limitations:** The specific numerical values for parameters $a$ and $b$ are not explicitly defined, relying on interpolation assumptions [S1, unofficial].

## Background
*   **Origin:** The method is described in the paper "Hierarchical Representation of Time-Varying Volume Data with Fourth-Root-of-Two Subdivision and Quadrilinear B-Spline Wavelets" [S1, unofficial].
*   **History:** It is part of a broader effort to compress time-varying volume data using 1/2 subdivision and B-spline wavelets [S1, unofficial].
*   **Usage:** Applied to hydrodynamics simulation data [S1, unofficial].

## Sources
[S1] Hierarchical Representation of Time-Varying Volume Data with Fourth-Root-of-Two Subdivision and Quadrilinear B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1398031/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
