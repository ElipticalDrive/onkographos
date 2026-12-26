# Exact Grid Traversal

Also called: Cylindrical Grid Approach, Discrete Grid Point Capture, USCG Intersection Calculation, USCG Scheme, Uniformly Sampled Cylindrical Grid (USCG) Line Tracing

## Overview
Exact Grid Traversal captures all discrete grid points a projection line passes through, primarily used in algebraic image reconstruction [S1, unofficial][S2]. It differs from Cartesian DDA methods by employing a Uniformly Sampled Cylindrical Grid (USCG) structure composed of cylindrical, radial, and axial planes [S2]. This approach speeds up line coefficient calculation by avoiding intersection point calculations for radial planes, leveraging the symmetry of the cylindrical geometry [S2].

## How it works
**Inputs:** Source point $S$, detector point $D$, grid parameters (number of slices $N$, number of rings $N/2$, radial length $r$, slice thickness $h$, source angle $\theta_s$) [S2].
**Outputs:** List of grid indices traversed by the line segment $SD$ [S1, unofficial][S2].

**Data Structures:**
*   **USCG Grid:** Defined by $N$ slices along the z-axis and $N/2$ rings in the xy-plane [S2].
*   **Ring $n$ ($n=1 \dots N/2$):** Contains $n_g = 4(2n - 1)$ grids [S2].
*   **Intersection List $P_t$:** A list of intersection points sorted by distance from $S$ [S2].
*   **Line Segment Info:** Stores slice number $S_n$, ring number $R_n$, and azimuthal angles $\phi_{P_k}, \phi_{P_{k+1}}$ [S2].

**Steps:**

1.  **Calculate Intersection Points:**
    Compute the intersection points of the line $SD$ with cylindrical and axial planes [S2].
    *   Project line $SD$ onto the XY plane to get $SD'$ [S2].
    *   Calculate distance $d$ of $SD'$ from the cylinder center:
        $$ d = \sqrt{\langle S, S \rangle - t^2 \langle S - D', S - D' \rangle} $$
        where
        $$ t = \frac{S \cdot (S - D')}{\langle S - D', S - D' \rangle} $$
        [S2].
    *   If $d \le R$ (where $R$ is the cylinder radius), the line intersects the cylinder [S2]. The intersection points are:
        $$ S + (t \pm k)(D - S) $$
        where
        $$ k = \sqrt{\frac{R^2 - d^2}{\langle S - D', S - D' \rangle}} $$
        [S2].
    *   Sort all intersection points by their distance to $S$ [S2].

2.  **Identify Line Segments:**
    Identify consecutive intersection points $P_k$ and $P_{k+1}$ from the sorted list [S2]. These points reside in the same ring and slice throughout the data collection process [S2].

3.  **Determine Grid Coordinates for Segment:**
    For each segment $P_k P_{k+1}$:
    *   Calculate the midpoint $P_m$:
        $$ P_m = \left\{ \frac{P_{(k+1)x} + P_{kx}}{2}, \frac{P_{(k+1)y} + P_{ky}}{2}, \frac{P_{(k+1)z} + P_{kz}}{2} \right\} $$
        [S2].
    *   Calculate Slice Number $S_n$:
        $$ S_n = \left\lfloor \frac{P_{mz}}{h} \right\rfloor $$
        [S2].
    *   Calculate Radius $d_m$ of $P_m$:
        $$ d_m = \sqrt{P_{mx}^2 + P_{my}^2} $$
        [S2].
    *   Calculate Ring Number $R_n$:
        $$ R_n = \left\lfloor \frac{d_m}{r} \right\rfloor $$
        [S2].
    *   Calculate Azimuthal Angles $\phi_{P_k}$ and $\phi_{P_{k+1}}$:
        $$ \phi_{P_k} = \text{atan2}(P_{ky}, P_{kx}) $$
        $$ \phi_{P_{k+1}} = \text{atan2}(P_{(k+1)y}, P_{(k+1)x}) $$
        [S2].
    *   Store $(S_n, R_n, \phi_{P_k}, \phi_{P_{k+1}})$ for the segment [S2].

4.  **Trace Grids for a Projection:**
    For each projection with source angle $\theta_s$:
    *   Update azimuthal angles:
        $$ \phi_{P_k}^{new} = \phi_{P_k} + \theta_s $$
        $$ \phi_{P_{k+1}}^{new} = \phi_{P_{k+1}} + \theta_s $$
        [S2].
    *   Keep $S_n$ and $R_n$ constant [S2].
    *   Calculate Grid Numbers $G_{P_k}$ and $G_{P_{k+1}}$ for the current ring $R_n$:
        *   Azimuthal step angle for ring $R_n$:
            $$ \Delta \phi_{R_n} = \frac{360}{4(2n - 1)} $$
            [S2].
        *   Grid number:
            $$ G_{P_k} = \left\lfloor \frac{\phi_{P_k}}{\Delta \phi_{R_n}} \right\rfloor + H_n $$
            where $H_n$ is the head of ring $R_n$ [S2].
    *   Determine Line Segment Head ($L_h$) and Tail ($L_t$) based on angle difference $|\phi_{P_k} - \phi_{P_{k+1}}|$ [S2]:
        *   **Case 1:** If $|\phi_{P_k} - \phi_{P_{k+1}}| < 180^\circ$:
            $$ L_h = \min(G_{P_k}, G_{P_{k+1}}) $$
            $$ L_t = \max(G_{P_k}, G_{P_{k+1}}) $$
            Iterate grids $G_i = L_h + i$ for $i \in [0, L_t - L_h]$ [S2].
        *   **Case 2:** If $|\phi_{P_k} - \phi_{P_{k+1}}| > 180^\circ$:
            The points are opposite across the positive X-axis [S2]. Use positive and negative index sets [S2].
            $$ L_h = \max(G_{P_k}, G_{P_{k+1}}) $$
            $$ L_t = \min(G_{P_k}, G_{P_{k+1}}) $$
            Iterate grids using the specific indexing logic for crossing the boundary (indices wrap around the ring) [S2].

**Parameters:** Grid dimensions consist of $N$ slices and $N/2$ rings. Each ring $n$ ($n = 1, 2, \dots, N/2$) has $n_g = 4(2n - 1)$ grids. Every grid has radial length $r$ and slice thickness $h$ [S2].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating point errors in `atan2` and angle comparisons can cause grid misassignment near boundaries [G].
*   **Boundary Crossing:** Case 2 (angle > 180) requires careful handling of index wrapping [S2]. The source mentions "positive and negative index set" but cuts off before fully defining the iteration logic beyond Eq. 16 [S2]. Implementers must ensure the wrap-around covers all grids between the points [G].
*   **Degenerate Input:** If $S$ and $D$ are collinear with the z-axis, $SD'$ has zero length, leading to division by zero in $t$ calculation [G].
*   **Ring Indexing:** The mapping between the calculated ring number $R_n$ (0-based from floor) and the formula parameter $n$ (1-based) must be consistent [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def exact_grid_traversal(S, D, N, r, h, p):
    """
    S: Source point (x, y, z)
    D: Detector point (x, y, z)
    N: Number of slices (and 2 * number of rings)
    r: Radial length of grid cells
    h: Slice thickness
    p: Number of projections (rotations)
    """
    # 1. Calculate Intersection Points
    S_xy = (S[0], S[1])
    D_xy = (D[0], D[1])
    vec_SD_prime = (S_xy[0] - D_xy[0], S_xy[1] - D_xy[1])
    dot_SD_prime = vec_SD_prime[0]**2 + vec_SD_prime[1]**2
    
    if dot_SD_prime == 0:
        return [] # Degenerate line collinear with z-axis [G]
        
    dot_S_SD_prime = S[0]*(S[0] - D_xy[0]) + S[1]*(S[1] - D_xy[1])
    t = dot_S_SD_prime / dot_SD_prime
    
    # Formula from source: d = sqrt(<S,S> - t^2 <S-D', S-D'>)
    mag_S_sq = S[0]**2 + S[1]**2
    d_sq = mag_S_sq - (t**2 * dot_SD_prime)
    if d_sq < 0: d_sq = 0
    d = math.sqrt(d_sq)
    
    R = (N / 2) * r 
    intersections = []
    if d <= R:
        k_sq = (R**2 - d_sq) / dot_SD_prime
        if k_sq < 0: k_sq = 0
        k = math.sqrt(k_sq)
        
        vec_DS = (D[0] - S[0], D[1] - S[1], D[2] - S[2])
        p1 = (S[0] + (t + k)*vec_DS[0], S[1] + (t + k)*vec_DS[1], S[2] + (t + k)*vec_DS[2])
        p2 = (S[0] + (t - k)*vec_DS[0], S[1] + (t - k)*vec_DS[1], S[2] + (t - k)*vec_DS[2])
        
        dist1 = math.sqrt((p1[0]-S[0])**2 + (p1[1]-S[1])**2 + (p1[2]-S[2])**2)
        dist2 = math.sqrt((p2[0]-S[0])**2 + (p2[1]-S[1])**2 + (p2[2]-S[2])**2)
        
        intersections.append((dist1, p1))
        intersections.append((dist2, p2))
        
    intersections.sort(key=lambda x: x[0])
    
    # 2. Identify Segments and Store Info
    line_segment_info = []
    
    for i in range(len(intersections) - 1):
        Pk = intersections[i][1]
        Pk1 = intersections[i+1][1]
        
        Pm = ((Pk[0]+Pk1[0])/2, (Pk[1]+Pk1[1])/2, (Pk[2]+Pk1[2])/2)
        Sn = math.floor(Pm[2] / h)
        dm = math.sqrt(Pm[0]**2 + Pm[1]**2)
        Rn = math.floor(dm / r)
        phi_Pk = math.atan2(Pk[1], Pk[0])
        phi_Pk1 = math.atan2(Pk1[1], Pk1[0])
        
        line_segment_info.append({
            'Sn': Sn, 'Rn': Rn, 'phi_k': phi_Pk, 'phi_k1': phi_Pk1
        })
        
    # 3. Trace for Projections
    all_traversed_grids = []
    delta_theta = 360 / p
    
    for i in range(1, p + 1):
        theta_s = i * delta_theta
        
        for seg in line_segment_info:
            Sn = seg['Sn']
            Rn = seg['Rn']
            phi_k = seg['phi_k']
            phi_k1 = seg['phi_k1']
            
            phi_k_new = phi_k + theta_s
            phi_k1_new = phi_k1 + theta_s
            
            n = Rn + 1
            delta_phi_Rn = 360 / (4 * (2 * n - 1))
            Hn = 0 # Ring head offset [G]
            
            G_Pk = math.floor(phi_k_new / delta_phi_Rn) + Hn
            G_Pk1 = math.floor(phi_k1_new / delta_phi_Rn) + Hn
            
            num_grids_in_ring = 4 * (2 * n - 1)
            traversed = []
            
            # Convert radians to degrees for comparison as per source
            diff_deg = math.degrees(abs(phi_k_new - phi_k1_new))
            
            if diff_deg < 180:
                Lh = min(G_Pk, G_Pk1)
                Lt = max(G_Pk, G_Pk1)
                for idx in range(Lt - Lh + 1):
                    g = Lh + idx
                    traversed.append((Sn, Rn, g % num_grids_in_ring))
            else:
                Lh = max(G_Pk, G_Pk1)
                Lt = min(G_Pk, G_Pk1)
                # Source [S2] cuts off after Eq. 16; standard wrap-around iteration used here [G].
                for idx in range(Lh, num_grids_in_ring):
                    traversed.append((Sn, Rn, idx))
                for idx in range(0, Lt + 1):
                    traversed.append((Sn, Rn, idx))
                    
            all_traversed_grids.extend(traversed)
            
    return all_traversed_grids
```

## Operating characteristics
*   **Time Complexity:** The calculation of coefficients is sped up by $O(N)$ compared to methods requiring radial plane intersections [S2].
*   **Memory Complexity:** Reduces storage burden of algebraic methods by a factor of the number of projections [S2].
*   **Strengths:** Efficient for algebraic reconstruction in cylindrical geometries; avoids expensive radial plane intersection calculations [S2].
*   **Limitations:** Naive implementation noted by the author [S1, unofficial].

## Background
*   **Origin:** The method is described in the context of 3D image reconstruction using algebraic algorithms [S2].
*   **History:** A naive implementation of the "Exact" grid traversal (capturing all discrete grid points) was written by the author of the line rasterization document [S1, unofficial]. The USCG scheme was proposed for 2D/3D image reconstruction [S2].

## Sources
[S1] Line Rasterization and Grid Traversal, https://trzy.org/line_rasterization/, fetched 2026-10-25 (unofficial)
[S2] Uniformly Sampled Polar and Cylindrical Grid Approach for 2D, 3D Image Reconstruction using Algebraic Algorithm, https://arxiv.org/abs/2208.12964v1, fetched 2026-10-27
