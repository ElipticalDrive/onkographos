# Distance Analysis with Uncertainty

Also called: Double cone distance measurement, Euclidean distance comparison

## Overview
Distance Analysis with Uncertainty computes the Euclidean distance between spatial locations on a CAD model and their corresponding interface points in a volumetric dataset (e.g., 3DCT) to visualize deviations [S1, unofficial]. It assigns a sign to the distance based on the double cone nappe where the interface point was found, and calculates an uncertainty metric by comparing minimum and maximum distances within a local neighborhood [S1, unofficial]. The method builds on [Curvature-Adaptive Double Cone Search](24174-curvature-adaptive-double-cone-search.md) by utilizing the nappe classification and search geometry established during the intersection refinement phase [S1, unofficial].

## How it works
**Inputs:**
1. A set of surface points $P_{CAD}$ from the CAD model [S1, unofficial].
2. For each $p \in P_{CAD}$, the corresponding interface point $p_{vol}$ in the volumetric dataset, determined by [Curvature-Adaptive Double Cone Search](24174-curvature-adaptive-double-cone-search.md) [S1, unofficial].
3. The nappe classification for each pair (inside or outside the double cone) [S1, unofficial].
4. The surface normal vector $\mathbf{n}$ at each $p \in P_{CAD}$ [S1, unofficial].
5. The base diameter $D_{cone}$ of the double cone used for the search [S1, unofficial].

**Outputs:**
1. A signed Euclidean distance value $d$ for each point [S1, unofficial].
2. An uncertainty value $u$ for each point [S1, unofficial].
3. Visual glyphs representing $d$ and $u$ for zoomed-in areas [S1, unofficial].

**Data Structures:**
*   **Distance Field:** A map from CAD surface point ID to scalar $d$ [G].
*   **Uncertainty Field:** A map from CAD surface point ID to scalar $u$ [G].
*   **Glyph Data:** For each point, store $\mathbf{n}$, $d$, $u$, and nappe status [G].

**Parameters:**
*   **Uncertainty Search Radius ($r_{unc}$):** 1 voxel. Chosen because the search space should be smaller than the smallest detectable feature in the dataset; features smaller than a voxel are not resolvable [S1, unofficial].

**Algorithm Steps:**
1. **Compute Signed Distance:** For each surface point $p$ on the CAD model, let $p_{vol}$ be the corresponding interface point found in the volume. Calculate the Euclidean distance $d = \| p - p_{vol} \|$. Determine the sign based on the nappe classification: if $p_{vol}$ is in the inside nappe, set $d_{signed} = +d$; if in the outside nappe, set $d_{signed} = -d$ [S1, unofficial].
2. **Compute Uncertainty:** For each surface point $p$ with corresponding ray direction $\mathbf{r}$ (from $p$ to $p_{vol}$), define a search neighborhood $\mathcal{N}$ as a region of radius $r_{unc} = 1$ voxel around the ray where the minimum distance was found. Search for all interface points $p'_{vol}$ within $\mathcal{N}$. Calculate the distance for each candidate $d' = \| p - p'_{vol} \|$. Find the maximum distance $d_{max} = \max_{p'_{vol} \in \mathcal{N}} (\| p - p'_{vol} \|)$. The uncertainty $u$ is the difference between the maximum and minimum distances: $u = d_{max} - d_{min}$, where $d_{min}$ is the distance $d$ computed in Step 1. In high curvature or rough regions, $d_{max}$ will be larger than $d_{min}$, resulting in higher $u$ [S1, unofficial].
3. **Render Glyphs:** For visualization in zoomed-in areas, draw a disc at $p$. Align the disc's normal with the surface normal $\mathbf{n}$. Set the disc diameter proportional to $D_{cone}$. Color the disc yellow if $d_{signed} > 0$ (inside nappe), blue if $d_{signed} < 0$ (outside nappe), and white if no difference was recorded [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_distance_and_uncertainty(cad_points, interface_points, nappe_flags, normals, cone_diameter, voxel_size=1.0):
    distances = {}
    uncertainties = {}
    for i, p in enumerate(cad_points):
        p_vol = interface_points[i]
        nappe = nappe_flags[i]
        n = normals[i]

        # Step 1: Signed Distance
        d = euclidean_distance(p, p_vol)
        if nappe == INSIDE_NAPPE:
            d_signed = d
        elif nappe == OUTSIDE_NAPPE:
            d_signed = -d
        else:
            d_signed = None
        distances[i] = d_signed

        # Step 2: Uncertainty
        ray_dir = normalize(p_vol - p)
        # Search for interface points within a 1-voxel radius cone around the ray [G]
        neighborhood = get_voxel_neighbors_in_cone(p, ray_dir, radius=1.0 * voxel_size)
        max_d = d  # Initialize to minimum distance to prevent negative uncertainty
        for p_prime in neighborhood:
            d_prime = euclidean_distance(p, p_prime)
            if d_prime > max_d:
                max_d = d_prime
        uncertainties[i] = max_d - d

    return distances, uncertainties
```

**Edge Cases and Pitfalls:**
*   **High Curvature/Roughness:** The uncertainty metric $u$ increases in these areas, reflecting measurement ambiguity rather than a computational error [S1, unofficial].
*   **No Interface Found:** If the double cone search fails to find an interface point, distance and uncertainty cannot be computed for that point [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The distance calculation is $O(1)$ per point after the search, and the uncertainty calculation requires a local neighborhood search [G].
*   **Memory Complexity:** Not given in the sources. Requires storage for the distance field, uncertainty field, and normal vectors for each CAD surface point [G].
*   **Strengths:** Provides immediate visual feedback on measurement reliability. The uncertainty metric highlights areas where the CAD-to-volume correspondence is ambiguous due to surface geometry [S1, unofficial].
*   **Limitations:** The technique does not take the interface shape into consideration [S1, unofficial]. It relies on the accuracy of the preceding [Curvature-Adaptive Double Cone Search](24174-curvature-adaptive-double-cone-search.md) [S1, unofficial].
*   **When to use:** When comparing CAD models to volumetric data where surface roughness or high curvature is present, and the user needs to distinguish between actual manufacturing deviations and measurement ambiguity [S1, unofficial].

## Background
This technique was introduced in the context of feature-centric volume visualization for comparing CAD models with 3DCT data [S1, unofficial]. It addresses the limitation of simple minimum-distance mapping, which ignores interface shape and provides no confidence metric in high-curvature regions [S1, unofficial]. The method was developed to provide a more robust quality assessment of manufactured parts against their digital designs [S1, unofficial].

## Sources
[S1] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
