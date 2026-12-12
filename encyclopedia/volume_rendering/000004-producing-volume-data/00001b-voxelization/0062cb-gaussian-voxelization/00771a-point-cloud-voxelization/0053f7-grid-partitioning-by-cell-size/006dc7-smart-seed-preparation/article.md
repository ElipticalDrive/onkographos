# Smart Seed Preparation

Also called: Seed Region Classification, Texture T_EXp Generation

## Overview
Smart Seed Preparation generates a classification texture ($T_{EXp}$) that identifies valid starting points (seeds) for a subsequent line-search vector field integration [S1]. It determines which surface fragments of a mesh $M$ should initiate stroke generation by classifying them into Core, Halo, or Contact regions based on their distance from the center of a grid cell [S1]. It sets itself apart from sibling methods by explicitly encoding a "permeability" factor to prevent strokes from different regions from merging, and by adapting the seed radius based on the local surface normal relative to the viewer [S1].

## How it works
**Inputs:**
*   Mesh $M$ with vertex positions and normals [S1].
*   Grid parameters: Origin $(o_x, o_y, o_z)$, Spacing $s$, Dimensions $(D_x, D_y, D_z)$ [from Parent].
*   Parameters:
    *   Cell size $cs$: Chosen dependent on a scaling factor $F$ and the distance of $M$ to the camera [S1].
    *   Seed radius $sr = \frac{1}{4} cs$ [S1].
    *   Contact region factor $\beta = 1.8$ [S1].
*   View vector $v$ and projection matrix [S1].

**Outputs:**
*   Preparation texture $T_{EXp}$ (RGB format) [S1].
    *   Red channel ($R$): Stroke color/region ID [S1].
    *   Green channel ($G$): Permeability factor $\rho$ [S1].
    *   Blue channel ($B$): Not specified in sources [G: assumed unused or zero].

**Data Structures:**
*   $T_{EXp}$: A 2D texture where each texel corresponds to a screen-space fragment [S1].
*   Fragment data: 3D position $p$, normal $n$, projected position $p_0$, projected vector $k_0(p)$ [S1].

**Steps:**

1.  **Render Mesh:** Render mesh $M$ into texture $T_{EXp}$ using a fragment shader [S1]. For each fragment with 3D position $p$ and normal $n$:
    a.  **Project Position:** Compute the projected point $p_0$ based on the fragment's 3D location $p$ and its normal, as described in Section 3.4.1 of [S1].
    b.  **Project Vector:** Project the normalized vector $k(p)$ onto the corresponding grid cell face to obtain the normalized vector $k_0(p)$ [S1].
    c.  **Identify Cell Center:** Determine the center $c$ of the grid cell face corresponding to the fragment's grid cell indices [S1].

2.  **Trimming Calculation:** Determine if the fragment is valid for seed generation [S1].
    a.  Calculate intermediate points:
        $$ q_1 = c + \frac{sr \cdot k_0(p)}{4} $$
        $$ q_2 = c - \frac{sr \cdot k_0(p)}{4} $$
    b.  Calculate dot products:
        $$ d_1 = \langle k_0(p), q_1 - p_0 \rangle $$
        $$ d_2 = \langle k_0(p), q_2 - p_0 \rangle $$
    c.  **Validity Check:** If $d_1$ and $d_2$ have the same sign, the fragment is invalid and should be discarded or marked as background [S1].

3.  **Region Classification:** Classify the fragment into region $C \in \{\text{Core, Halo, Contact}\}$ based on the distance from the center $c$. Let $dist = \|p_0 - c\|$ [S1].
    *   **Core:** $dist < \frac{1}{2} sr$
    *   **Halo:** $\frac{1}{2} sr \le dist < sr$
    *   **Contact:** $sr \le dist < \beta \cdot sr$
    *   **Outside:** $dist \ge \beta \cdot sr$ (Treated as background/no stroke) [S1].

4.  **Modify Seed Radius:** For fragments on faces turning away from the viewer, increase the effective seed radius to $srm$:
    $$ srm = sr \cdot (2 - |\langle v, n \rangle|) $$
    where $v$ is the view vector and $n$ is the surface normal [S1]. Note: The classification boundaries in Step 3 use $sr$, but the trimming and subsequent line search may use $srm$ for adaptive sizing [S1].

5.  **Encode Output:** Write values to $T_{EXp}$ channels [S1]:
    *   **Red Channel ($R$):**
        *   Core: $0$
        *   Halo: $0.6$ (or a value in $[0, 1[$) [S1]
        *   Contact: $1$ (Background color, indicating no stroke should be drawn from here directly) [S1]
    *   **Green Channel ($G$):** Permeability factor $\rho$ [S1].
        *   Core: $0$
        *   Halo: $0$
        *   Contact: $\rho = \frac{\|p_0 - c\| - sr}{sr \cdot (\beta - sr)}$
        *   Outside: $0$ (or undefined) [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smart_seed_preparation(fragments, cell_size, beta=1.8):
    """
    Generates the T_EXp texture for smart seed preparation.
    fragments: list of dicts with keys 'p', 'n', 'p0', 'k0', 'c', 'v'
    Returns list of (R, G, B) tuples.
    """
    sr = cell_size / 4.0
    results = []
    
    for frag in fragments:
        p = frag['p']
        n = frag['n']
        p0 = frag['p0']
        k0 = frag['k0']
        c = frag['c']
        v = frag.get('v', (0, 0, -1)) # View vector, assumed normalized [G]
        
        # 1. Trimming Calculation
        q1 = [c[i] + sr * k0[i] / 4.0 for i in range(3)]
        q2 = [c[i] - sr * k0[i] / 4.0 for i in range(3)]
        
        d1 = sum(k0[i] * (q1[i] - p0[i]) for i in range(3))
        d2 = sum(k0[i] * (q2[i] - p0[i]) for i in range(3))
        
        if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
            results.append((1.0, 0.0, 0.0)) # Invalid fragment
            continue
            
        # 2. Region Classification
        dist = sum((p0[i] - c[i])**2 for i in range(3)) ** 0.5
        
        if dist < 0.5 * sr:
            region = "Core"
        elif dist < sr:
            region = "Halo"
        elif dist < beta * sr:
            region = "Contact"
        else:
            region = "Outside"
            
        # 3. Modify Seed Radius (for faces turning away)
        # srm = sr * (2.0 - abs(dot(v, n))) # Not used in encoding, kept for reference [S1]
        
        # 4. Encode Output
        if region == "Core":
            R, G = 0.0, 0.0
        elif region == "Halo":
            R, G = 0.6, 0.0
        elif region == "Contact":
            R = 1.0
            denominator = sr * (beta - sr)
            if denominator == 0:
                G = 0.0
            else:
                G = (dist - sr) / denominator
        else: # Outside
            R, G = 1.0, 0.0
            
        results.append((R, G, 0.0))
        
    return results
```

**Edge Cases and Pitfalls:**
*   **Invalid Fragments:** The trimming check ($d_1, d_2$ same sign) discards fragments where the vector field alignment is inconsistent with the seed geometry [S1].
*   **Permeability Gradient:** The permeability factor $\rho$ for the Contact region produces a smooth gradient from the outside of the contact region to the edge of the halo region, preventing different strokes from merging [S1].
*   **View Vector Dependency:** The modified seed radius $srm$ depends on the view vector $v$ and surface normal $n$ [S1].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of screen pixels or fragments, as it processes each fragment independently in the shader [S1].
*   **Memory Complexity:** $O(W \cdot H)$ for the texture $T_{EXp}$, where $W, H$ are screen dimensions [S1].
*   **Strengths:** Prevents stroke merging via permeability; adapts to surface orientation; seamless integration with line search [S1].
*   **Limitations:** Requires a prior rasterization pass; sensitive to grid cell size selection relative to mesh distance [S1].

## Background
The method was introduced in the "Sline" paper for seamless line illustration in interactive biomedical visualization [S1]. It is part of a pipeline that includes grid partitioning, voxelization, and line search [S1]. The specific parameters ($\beta=1.8$, $sr=cs/4$) are tuned for this application [S1].

## Sources
[S1] Sline: Seamless Line Illustration for Interactive Biomedical Visualization, https://doi.org/10.2312/vcbm.20161281, fetched 2026-10-29
