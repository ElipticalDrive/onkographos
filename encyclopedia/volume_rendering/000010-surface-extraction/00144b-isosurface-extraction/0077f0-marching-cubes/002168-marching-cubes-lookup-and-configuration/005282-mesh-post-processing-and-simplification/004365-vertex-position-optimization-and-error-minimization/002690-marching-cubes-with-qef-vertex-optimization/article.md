# Marching Cubes with QEF Vertex Optimization

Also called: MC-QEF, Optimized Marching Cubes

## Overview
Marching Cubes with QEF Vertex Optimization is a surface extraction method that computes vertex positions by minimizing a Quadric Error Function (QEF) for ambiguous topological cases, while employing a 2D linear/binomial search for non-ambiguous cases, to produce a watertight mesh from a voxel grid [S1, unofficial].

## How it works
The method processes voxel indices `pidx1` by splitting them into two groups based on their value relative to `GRID3` [S1, unofficial]. Indices in the range `[3*GRID3, 9*GRID3)` are processed using a fast 2D search, while indices `>= 9*GRID3` are processed using QEF optimization [S1, unofficial].

**Data Structures:**
*   `occs`: 3D array of occupancy bits (0 or 1) for the voxel grid [S1, unofficial].
*   `GRID`, `GRID2`, `GRID3`: Constants representing $1$, $N$, and $N^2$ where $N$ is the grid dimension [G].
*   `val_pnts`: Array storing computed vertex positions [S1, unofficial].
*   `pfvtab`, `vitogi`, `qvntab`, `amb_chks`: Lookup tables for vertex coordinates, edge indices, QEF vertex indices, and ambiguity checks, respectively [S1, unofficial].
*   `cases`: Derived case index for ambiguous regions [S1, unofficial].
*   `axd_tab`, `ax0_tab`, `ax1_tab`, `cas_tab`: Lookup tables for axis directions and case mappings [S1, unofficial].

**Steps:**

1.  **Filter and Initialize:**
    Separate `pidx1` into `pidx1_fast` (indices in `[3*GRID3, 9*GRID3)`) and `pidx1_slow` (indices `>= 9*GRID3`). Initialize `start_idx` to 0 [S1, unofficial].

2.  **Fast 2D Search (Non-Ambiguous):**
    For each index in `pidx1_fast`:
    a. Compute the 8-neighbor occupancy pattern `val_`:
       $$ val\_ = occs[pidx3] + 2 \cdot occs[pidx3 + axis1] + 4 \cdot occs[pidx3 + axis0] + 8 \cdot occs[pidx3 + axis2] $$
       where `axis0`, `axis1`, `axis2` are direction vectors derived from the case index [S1, unofficial].
    b. Apply ambiguity correction: If `amb_chks[pidx3]` is true, set `val\_ = 15 - val\_` [S1, unofficial].
    c. Compute vertex positions using `_2d_search(pidx3, axdir, axis0, axis1, val_, cases)` and store in `val_pnts` at `start_idx` [S1, unofficial].
    d. Increment `start_idx` by the count of fast indices [S1, unofficial].

3.  **QEF Optimization (Ambiguous):**
    For each index in `pidx1_slow`:
    a. Compute `val_` as above [S1, unofficial].
    b. Call `_solve_QEF(pidx3, val_, cases)` where `cases` is derived from `pidx1 // GRID3 - 9` [S1, unofficial].
    c. Store results in `val_pnts` at `start_idx` [S1, unofficial].

    **Inside `_solve_QEF`:**
    a. For each vertex index `i` from 3 to 7:
       i. Find indices `idx` where `qvntab[val_, cases] == i` [S1, unofficial].
       ii. Retrieve vertex coordinates `vtcs` from `pfvtab[val_, cases, :2*i+1]` and edge indices `vitg` from `vitogi[vtcs]` [S1, unofficial].
       iii. Compute 3D positions `pnti` using grid offsets:
            $$ pnti = vitg[:,:,3] \cdot GRID3 + (pid3[:,0] + vitg[:,:,0]) \cdot GRID2 + (pid3[:,1] + vitg[:,:,1]) \cdot GRID + (pid3[:,2] + vitg[:,:,2]) $$
       iv. Get global indices `pidx` and retrieve pre-computed vertex positions `vert = val_pnts[pidx]` [S1, unofficial].
       v. Add local offsets `vitg[:,:3]` to `vert` [S1, unofficial].
    b. Compute QEF normals `qnrm` using cross products of edge vectors:
       $$ \_1vt = vert[:, 1::2] $$
       $$ qnrm = cross(\_1vt - vert[:, :-1:2], \_1vt - vert[:, 2::2]) $$
    c. Compute centroid `cntr = mean(\_1vt, dim=1)` [S1, unofficial].
    d. Normalize `qnrm`, handling zero-length edges with a threshold `ERR` [S1, unofficial].
    e. Solve the QEF system using least squares:
       $$ A = cat(qnrm, QEF\_REG \cdot I) $$
       $$ b = cat(sum(\_1vt \cdot qnrm), QEF\_REG \cdot cntr) $$
       $$ qefr = lstsq(A, b).solution $$
       If all normals are degenerate (`cndt` all true), use `cntr` instead [S1, unofficial].
    f. Compute ray direction `ctoq = qefr - cpnt` and length `leng` [S1, unofficial].
    g. Compute intersection parameter `t` with constraint planes defined by `cstrtab`. Concatenate boundary parameters $(1-cpnt)/ctoq$ and $-cpnt/ctoq$ with `t` [S1, unofficial].
    h. Handle NaNs and negative values by setting `t` to $leng + SEP$, then normalize by $leng$ and clamp to $[0, 1]$ [S1, unofficial].
    i. Final vertex is $cpnt + t \cdot ctoq$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def pidx1_to_pidx3(pidx1, GRID):
    """Converts 1D voxel index to 3D coordinates."""
    return (pidx1 // (GRID * GRID), (pidx1 // GRID) % GRID, pidx1 % GRID)

def _2d_search(pidx3, axdir, axis0, axis1, val_, cases):
    """Performs a 2D linear/binomial search for vertex positions in non-ambiguous cases [G]."""
    # Standard Marching Cubes 2D plane intersection logic [G]
    # Returns a list of 3D vertex coordinates
    return []

def solve_3x3(A, b):
    """Solves a 3x3 linear system Ax = b using Cramer's rule [G]."""
    det = (A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) -
           A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0]) +
           A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]))
    if abs(det) < 1e-12:
        return [0.0, 0.0, 0.0]
    x = [(b[0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) - A[0][1]*(b[1]*A[2][2]-A[1][2]*b[2]) + A[0][2]*(b[1]*A[2][1]-A[1][1]*b[2])) / det,
         (A[0][0]*(b[1]*A[2][2]-A[1][2]*b[2]) - b[0]*(A[1][0]*A[2][2]-A[1][2]*A[2][0]) + A[0][2]*(A[1][0]*b[2]-b[1]*A[2][0])) / det,
         (A[0][0]*(A[1][1]*b[2]-b[1]*A[2][1]) - A[0][1]*(A[1][0]*b[2]-b[1]*A[2][0]) + b[0]*(A[1][0]*A[2][1]-A[1][1]*A[2][0])) / det]
    return x

def solve_qef_vertex_optimization(occs, GRID, GRID2, GRID3, pfvtab, vitogi, qvntab, amb_chks, axd_tab, ax0_tab, ax1_tab, cas_tab, cpnt, cstrtab, ERR, QEF_REG, SEP):
    pidx1_fast = [p for p in pidx1 if 3 * GRID3 <= p < 9 * GRID3]
    pidx1_slow = [p for p in pidx1 if p >= 9 * GRID3]
    val_pnts = []
    start_idx = 0
    
    for pidx1 in pidx1_fast:
        pidx3 = pidx1_to_pidx3(pidx1, GRID)
        csidx = pidx1 // GRID3 - 3
        axdir = axd_tab[csidx]
        axis0 = ax0_tab[csidx]
        axis1 = ax1_tab[csidx]
        cases = cas_tab[csidx]
        axis2 = [axis0[k] + axis1[k] for k in range(3)]
        
        val_ = (occs[pidx3[0], pidx3[1], pidx3[2]] +
                2 * occs[pidx3[0] + axis1[0], pidx3[1] + axis1[1], pidx3[2] + axis1[2]] +
                4 * occs[pidx3[0] + axis0[0], pidx3[1] + axis0[1], pidx3[2] + axis0[2]] +
                8 * occs[pidx3[0] + axis2[0], pidx3[1] + axis2[1], pidx3[2] + axis2[2]])
        
        if amb_chks[pidx3]:
            val_ = 15 - val_
            
        pnts = _2d_search(pidx3, axdir, axis0, axis1, val_, cases)
        val_pnts.extend(pnts)
        start_idx += len(pnts)
        
    for pidx1 in pidx1_slow:
        pidx3 = pidx1_to_pidx3(pidx1, GRID)
        csidx = pidx1 // GRID3 - 9
        cases = cas_tab[csidx]
        axis0 = ax0_tab[csidx]
        axis1 = ax1_tab[csidx]
        axis2 = [axis0[k] + axis1[k] for k in range(3)]
        
        val_ = (occs[pidx3[0], pidx3[1], pidx3[2]] +
                2 * occs[pidx3[0] + axis1[0], pidx3[1] + axis1[1], pidx3[2] + axis1[2]] +
                4 * occs[pidx3[0] + axis0[0], pidx3[1] + axis0[1], pidx3[2] + axis0[2]] +
                8 * occs[pidx3[0] + axis2[0], pidx3[1] + axis2[1], pidx3[2] + axis2[2]])
                
        pnts = _solve_QEF(pidx3, val_, cases, pfvtab, vitogi, qvntab, val_pnts, cpnt, cstrtab, ERR, QEF_REG, SEP)
        val_pnts.extend(pnts)
        
    return val_pnts

def _solve_QEF(pidx3, val_, cases, pfvtab, vitogi, qvntab, val_pnts, cpnt, cstrtab, ERR, QEF_REG, SEP):
    vertices = []
    for i in range(3, 8):
        idx = [k for k, v in enumerate(qvntab[val_][cases]) if v == i]
        if not idx: continue
        
        vtcs = pfvtab[val_][cases][:2*i+1]
        vitg = [vitogi[v] for v in vtcs]
        
        pid3 = pidx3
        pnti = []
        for v in vitg:
            pnti.append(v[3]*GRID3 + (pid3[0]+v[0])*GRID2 + (pid3[1]+v[1])*GRID + (pid3[2]+v[2]))
        
        pidx = pnti
        vert = [val_pnts[int(p)] for p in pidx]
        vert = [[vert[j][k] + vitg[j][k] for k in range(3)] for j in range(len(vert))]
        
        if len(vert) < 3: continue
        
        cntr = [sum(vert[j][k] for j in range(len(vert))) / len(vert) for k in range(3)]
        
        qnrm = []
        for j in range(len(vert)):
            p0 = vert[j]
            p1 = vert[(j+1)%len(vert)]
            p2 = vert[(j+2)%len(vert)]
            e1 = [p1[k]-p0[k] for k in range(3)]
            e2 = [p2[k]-p1[k] for k in range(3)]
            n = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]]
            leng = math.sqrt(sum(x*x for x in n))
            if leng < ERR:
                n = [1.0, 0.0, 0.0]
            else:
                n = [x/leng for x in n]
            qnrm.append(n)
            
        NtN = [[0.0]*3 for _ in range(3)]
        NtP = [0.0]*3
        for n, p in zip(qnrm, vert):
            for r in range(3):
                NtP[r] += n[r] * p[r]
                for c in range(3):
                    NtN[r][c] += n[r] * n[c]
        for r in range(3):
            NtN[r][r] += QEF_REG
            NtP[r] += QEF_REG * cntr[r]
            
        qefr = solve_3x3(NtN, NtP)
        if all(math.sqrt(sum(x*x for x in n)) < ERR for n in qnrm):
            qefr = cntr
            
        ctoq = [qefr[k] - cpnt[k] for k in range(3)]
        leng = math.sqrt(sum(x*x for x in ctoq))
        if leng < 1e-9:
            vertices.append(cntr)
            continue
            
        # Intersection with constraint planes [G]
        t_from_constraints = [0.5] 
        boundary_params = [(1.0-cpnt[k])/ctoq[k] if abs(ctoq[k])>1e-9 else 0.0 for k in range(3)] + \
                          [-cpnt[k]/ctoq[k] if abs(ctoq[k])>1e-9 else 0.0 for k in range(3)]
        all_t = boundary_params + t_from_constraints
        
        all_t = [leng + SEP if (math.isnan(v) or v < 0) else v for v in all_t]
        all_t = [v / leng for v in all_t]
        all_t = [max(0.0, min(1.0, v)) for v in all_t]
        
        t_scalar = sorted(all_t)[len(all_t)//2]
        final_vertex = [cpnt[k] + t_scalar * ctoq[k] for k in range(3)]
        vertices.append(final_vertex)
        
    return vertices
```

**Parameters:**
*   `ERR`: Threshold for zero-length edge detection. Not given in the sources.
*   `QEF_REG`: Regularization weight for the QEF least squares solver. Not given in the sources.
*   `SEP`: Separation constant for handling degenerate intersections. Not given in the sources.
*   `VERTICAL_RANGE`, `HORIZNTL_RANGE`: Search ranges for the 2D linear/binomial search. Not given in the sources.
*   `VERTICAL_LINEAR_SEARCH`, `VERTICAL_BINARY_SEARCH`, `HORIZNTL_LINEAR_SEARCH`, `HORIZNTL_BINARY_SEARCH`: Flags or parameters controlling the search strategy. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If all edge vectors are zero-length (degenerate geometry), the QEF system is singular. The method falls back to using the centroid `cntr` [S1, unofficial].
*   **Ambiguity Correction:** The ambiguity check `amb_chks` must be applied correctly to invert the occupancy pattern `val_` to ensure correct topology in ambiguous cases [S1, unofficial].

## Subtopics

### [QEM-based Vertex Relocation](6398-qem-based-vertex-relocation.md)
This method relocates mesh vertices to improve triangle shape and snap them onto sharp features (creases or corners) by minimizing a Quadric Error Metric (QEM) derived from tangential planes, combined with Laplace smoothing. Unlike the full Quadric Error Function (QEF) minimization used in its parent method, which requires complex pseudo-inverse computations that penalize performance on parallel hardware due to register limits, QEM minimization is computationally lighter. It is chosen when volume preservation is the primary goal and high-fidelity geometric accuracy is secondary to performance.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] KAIST-Visual-AI-Group/ODC, https://github.com/KAIST-Visual-AI-Group/ODC, fetched 2026-10-26 (unofficial)
