# CakES MCS Layout

Also called: CakES, Cake View, MCS View

## Overview
CakES MCS Layout is a 3D visualization metaphor for Minimal Cut Sets (MCSs) in fault tree analysis, representing MCSs as cylindrical "cakes" arranged in concentric rings and levels based on their Fault Probability (FP) [S1, book]. It maps abstract logical structures into a spatial layout where proximity and height encode risk and composition [S1, book]. It sets itself apart from general volume rendering methods by being a structural, glyph-based layout algorithm specifically designed for fault tree analysis [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of Minimal Cut Sets (MCSs), each with a computed Fault Probability (FP) and a list of Basic Events (BEs) [S1, book]. The number of BEs in an MCS is denoted as $n$ [S1, book].
*   **Output:** A 3D layout where each MCS is represented as a cylinder positioned at coordinates $(x, y, z)$ with height $h$ [S1, book].

**Data Structures:**
*   **MCS Object:** Contains a list of BEs, the computed FP, and the number of BEs $n$ [S1, book].
*   **Level:** A grouping of MCSs with similar FP ranges [S1, book].
*   **Ring:** A concentric circle within a level, indexed by `RingNo` [S1, book].

**Parameters:**
*   $R_s$: Base radius of an MCS plus empty distance, fixed at $18.5$ (derived from source text `0*.5 + 1 8`) [S1, book].
*   `RingNo`: Integer index of the ring [S1, book].
*   $h$: Height of the MCS cylinder in the y-direction [S1, book].

**Steps:**
1.  **Compute Fault Probability:** For each MCS, compute its FP as the product of the FPs of its constituent BEs [S1, book].
2.  **Determine Levels:** Group MCSs into levels based on their FP values; the user can manipulate level boundaries using menu sliders [S1, book].
3.  **Compute Radii:**
    *   Calculate the base radius $R_s = 18.5$ [S1, book].
    *   For each ring in a level, calculate the ring radius $R_c$ using $R_c = R_s \times \text{RingNo}$ [S1, book].
    *   Calculate the level radius $R_h$ using $R_h = R_s + R_c$ [S1, book].
4.  **Calculate MCS Counts:**
    *   Calculate the number of MCSs per ring $m_r$ using the source formula $m_r = \max(\text{NoMCS}) = \pi \arcsin \frac{R_s}{R_c}$ (source text is garbled as `π arcsin Rs Rc`) [S1, book].
    *   Calculate the number of MCSs per level $m_h$ by summing $m_r$ for all rings in that level: $m_h = \sum_{r \in \text{ring}} m_r$ [S1, book].
    *   Calculate the total number of MCSs $m$ by summing $m_h$ for all levels: $m = \sum_{h \in \text{levels}} m_h$ [S1, book].
5.  **Place MCSs:**
    *   Each MCS is represented as a cylinder with radius determined by $R_s$ [S1, book].
    *   The height $h$ in the y-direction is determined by the number of BEs $n$ in the MCS [S1, book].
    *   Placement of BEs within the MCS cylinder depends on $n$: if $n = 1$, the BE is placed in the center of the MCS $(x, y, z)$ [S1, book]. If $n = 2$, BEs are placed in a specific configuration (details cut off in source) [S1, book]. A maximum of six BEs are visualized [S1, book].
    *   MCSs are distributed within the rings defined by $R_c$ and $R_h$ [S1, book].
6.  **Visual Enhancements:**
    *   A black ring is placed around each group of MCSs to improve distinguishability and reduce color contrast errors [S1, book].
    *   Coloring is applied based on risk level (Low, Medium, High) with specific colors for normal vision and color vision deficiency (Protanopia, Deuteropia, Tritanopia) [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_cakes_layout(mcs_list, rs_base=18.5):
    """
    Computes the 3D layout for CakES MCS visualization.
    Args:
        mcs_list: List of MCS objects, each with 'fps' (list of BE probabilities) and 'bes' (list of BEs).
        rs_base: Base radius Rs (default 18.5).
    Returns:
        List of MCS layout objects with 'x', 'y', 'z', 'h', 'ring_no', 'level_idx'.
    """
    # Step 1: Compute Fault Probability for each MCS
    for mcs in mcs_list:
        mcs.fp = 1.0
        for be_fp in mcs.fps:
            mcs.fp *= be_fp
        mcs.n = len(mcs.bes)

    # Step 2: Group into Levels based on FP
    # Source states user manipulates levels via sliders; exact binning logic is not provided [G].
    sorted_mcs = sorted(mcs_list, key=lambda m: m.fp)
    levels = []
    if sorted_mcs:
        chunk_size = max(1, len(sorted_mcs) // 3)
        for i in range(0, len(sorted_mcs), chunk_size):
            levels.append(sorted_mcs[i:i+chunk_size])

    layouts = []

    for level_idx, level_mcs in enumerate(levels):
        # Step 3 & 4: Determine Rings and Calculate Counts
        # Source formula for ring capacity mr is garbled; exact distribution logic is not provided [G].
        rings = []
        current_ring_mcs = []
        ring_capacity = 10 # Default capacity for demonstration
        for mcs in level_mcs:
            current_ring_mcs.append(mcs)
            if len(current_ring_mcs) >= ring_capacity:
                rings.append(current_ring_mcs)
                current_ring_mcs = []
        if current_ring_mcs:
            rings.append(current_ring_mcs)

        # Step 5: Calculate Radii and Place MCSs
        for ring_no, ring_mcs in enumerate(rings):
            ring_no_calc = ring_no + 1
            rc = rs_base * ring_no_calc
            rh = rs_base + rc

            num_mcs_in_ring = len(ring_mcs)
            angle_step = 2 * math.pi / num_mcs_in_ring if num_mcs_in_ring > 0 else 0

            for i, mcs in enumerate(ring_mcs):
                angle = i * angle_step
                x = rc * math.cos(angle)
                z = rc * math.sin(angle)
                y = 0.0

                # Height h based on n; source does not specify exact scaling formula [G].
                unit_height = 1.0
                h = mcs.n * unit_height

                layouts.append({
                    'mcs': mcs,
                    'x': x, 'y': y, 'z': z,
                    'h': h,
                    'ring_no': ring_no_calc,
                    'level_idx': level_idx
                })

    return layouts
```

**Edge Cases and Pitfalls:**
*   Empty levels are not displayed [S1, book].
*   Colors must avoid confusion for Protanopia, Deuteropia, and Tritanopia; red and green are not neighbors [S1, book].
*   The formula for $m_r$ is ambiguous in the source [S1, book].
*   BE placement for $n > 2$ is not fully detailed in the source [S1, book].

## Operating characteristics

## Background
CakES MCS Layout was introduced in the context of fault tree analysis visualization [S1, book]. It is described in the DFU Volume 2, Scientific Visualization: Interactions, Features, Metaphors [S1, book]. The method aims to provide a 3D metaphor for Minimal Cut Sets, using "cakes" to represent MCSs [S1, book].

## Sources
[S1] DFU, Volume 2, Scientific Visualization: Interactions, Features, Metaphors, Complete Volume, https://doi.org/10.4230/dfu.vol2.sciviz.2011, fetched 2026-10-26 (book)
