# Dual Contouring 2D

Also called: DualContour2, dc2

## Overview
Dual Contouring 2D is a surface extraction method that generates a 2D polygonal mesh (vertices and edges) from a scalar field defined on a 2D uniform grid [S1, unofficial]. It places a single vertex inside each grid cell intersecting the isosurface, positioning it via Quadratic Error Function (QEF) minimization using Hermite data (intersection points and surface normals) [S1, unofficial].

## How it works
**Inputs:**
- `ft`: Enum specifying the scalar field function (`FT_UNIT_SPHERE` or `FT_HEART`) [S1, unofficial].
- `xs`, `xt`: Starting and ending x-coordinates of the domain [S1, unofficial].
- `ys`, `yt`: Starting and ending y-coordinates of the domain [S1, unofficial].
- `n`: Number of grid cells in the y-direction [S1, unofficial].
- `p`: Output buffer for mesh vertices, stored as an array of `float2` (x, y) [S1, unofficial].
- `pcap`: Capacity of the vertex output buffer `p` [S1, unofficial].
- `pcnt`: Output variable storing the actual count of generated vertices [S1, unofficial].
- `edges`: Output buffer for mesh edges, stored as an array of `int2` (vertex index pairs) [S1, unofficial].
- `ecap`: Capacity of the edge output buffer `edges` [S1, unofficial].
- `ecnt`: Output variable storing the actual count of generated edges [S1, unofficial].

**Outputs:**
- `p`: Populated with vertex coordinates [S1, unofficial].
- `pcnt`: Number of valid vertices in `p` [S1, unofficial].
- `edges`: Populated with edge indices [S1, unofficial].
- `ecnt`: Number of valid edges in `edges` [S1, unofficial].

**Data Structures:**
Temporary arrays allocated per cell processing: `S` (scalar values), `I` (intersection points), `N` (surface normals), `E` (edge indices/flags), `ENS` (edge normal signs), `H` (horizontal edge vertex indices), `V` (vertical edge vertex indices), and `QEF` (Quadratic Error Function coefficients) [S1, unofficial].

**Steps:**
1. **Dispatch:** Call `GenericDualContour2` with the specified `FunctionType` `ft` [S1, unofficial].
2. **Initialization:** Allocate temporary arrays `S`, `I`, `N`, `E`, `ENS`, `H`, `V`, `QEF` [S1, unofficial]. Initialize `*pcnt = 0` and `*ecnt = 0` [S1, unofficial].
3. **Row Processing Loop:** Iterate through each row `l` from `0` to `n - 2` [S1, unofficial].
   - Compute `prevy` and `y` coordinates for the current strip [S1, unofficial].
   - **Sample Scalar Field:** Evaluate the scalar field at the current row's y-coordinate across the x-domain to populate `s[NEXTS(l)]` [S1, unofficial].
   - **Collect Intersection Edges:** For the strip between `prevy` and `y`, identify grid cells intersecting the isosurface and compute intersection points and normals for the horizontal edges using `CollectIntersectionEdges2` and `SolveIntersection2` [S1, unofficial]. This produces intersection data `ix[NEXTR(l)]`, `iy[NEXTR(l)]` and normals `nx[NEXTR(l)]`, `ny[NEXTR(l)]` [S1, unofficial].
   - **Sample Gradient:** Compute surface normals at the intersection points using `SampleGradient2` [S1, unofficial].
   - **Construct QEF:** For each cell in the current row, construct a Quadratic Error Function (QEF) using intersection points and normals from the current row (`CURR`) and the next row (`NEXTR`), along with edge signs `ens` [S1, unofficial]. The QEF minimizes the distance of the vertex to the planes defined by the Hermite data [S1, unofficial]. `ConstructQEF2` computes the QEF coefficients and determines the number of vertices `nQEF` to be generated for this row's cells [S1, unofficial].
   - **Check Capacity:** If `*pcnt + nQEF > pcap`, return `false` (buffer overflow) [S1, unofficial].
   - **Solve QEF:** Solve the QEF for each cell in the row to find the optimal vertex position [S1, unofficial]. Store the resulting vertices in `p` starting at index `2 * (*pcnt)` [S1, unofficial].
   - **Update Vertex Count:** Increment `*pcnt` by `nQEF` [S1, unofficial].
   - **Generate Horizontal Edges:** Iterate through the cells in the row [S1, unofficial]. If both the current horizontal edge index `h1[c]` and the previous horizontal edge index `h1[c-1]` are valid (not -1), create an edge between the corresponding vertices in the output buffer `edges` [S1, unofficial]. Check `ecap` before adding [S1, unofficial].
   - **Generate Vertical Edges:** Iterate through the cells [S1, unofficial]. If both the current vertical edge index `h0[c]` and the current horizontal edge index `h1[c]` are valid (not -1), create an edge between the corresponding vertices [S1, unofficial]. Check `ecap` before adding [S1, unofficial].
4. **Cleanup:** Free all temporary arrays [S1, unofficial].
5. **Return:** Return `true` on success [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def DualContour2(ft, xs, xt, ys, yt, n, p, pcap, pcnt, edges, ecap, ecnt):
    # [S1, unofficial] Dispatch to generic implementation
    return GenericDualContour2(ft, xs, xt, ys, yt, n, p, pcap, pcnt, edges, ecap, ecnt)

def GenericDualContour2(ft, xs, xt, ys, yt, n, p, pcap, pcnt, edges, ecap, ecnt):
    # [S1, unofficial] Allocate temporary arrays
    S = [None] * (n + 1)
    Ix = [None] * (n + 1)
    Iy = [None] * (n + 1)
    Nx = [None] * (n + 1)
    Ny = [None] * (n + 1)
    ENS = [None] * (n + 1)
    H = [None] * (n + 1)
    QEF = [None] * n

    pcnt[0] = 0
    ecnt[0] = 0

    xstep = (xt - xs) / n
    ystep = (yt - ys) / n
    ncells = n
    nsamples = n  # [G] Standard grid sampling density
    en = [False] * n  # [G] Edge intersection flags

    prevy = ys + ystep
    last = 0
    for l in range(n - 1):
        y = prevy + ystep

        # [S1, unofficial] Sample scalar field at current row y
        S[l + 1] = Sample2(ft, xs, xt + xstep, y, y, nsamples)

        # [S1, unofficial] Collect intersection edges and points for the strip between prevy and y
        xlow, ylow, xhigh, yhigh, ENS[l + 1], en[l + 1] = CollectIntersectionEdges2(
            xs, xt + xstep, prevy, prevy, xs, xt + xstep, y, y,
            S[l], S[l + 1], nsamples, ncells
        )

        # [S1, unofficial] Solve for intersection points (linear interpolation on edges)
        Ix[l + 1], Iy[l + 1] = SolveIntersection2(xlow, ylow, xhigh, yhigh, en[l + 1])

        # [S1, unofficial] Sample gradients at intersection points
        Nx[l + 1], Ny[l + 1] = SampleGradient2(Ix[l + 1], Iy[l + 1], en[l + 1])

        # [S1, unofficial] Construct QEF for each cell in the row
        nQEF = ConstructQEF2(
            Ix[l], Iy[l], Ix[l + 1], Iy[l + 1],
            Nx[l], Ny[l], Nx[l + 1], Ny[l + 1],
            ENS[l], ENS[l + 1], ncells, QEF, H[l + 1]
        )

        # [S1, unofficial] Check vertex buffer capacity
        if pcnt[0] + nQEF > pcap:
            return False

        # [S1, unofficial] Solve QEF and store vertices
        SolveQEF2(QEF, p, pcnt[0], nQEF)
        pcnt[0] += nQEF

        # [S1, unofficial] Generate horizontal edges
        base1 = pcnt[0] - nQEF
        h1 = H[l + 1]
        for c in range(1, ncells - 1):
            if h1[c] != -1 and h1[c - 1] != -1:
                if ecnt[0] + 1 > ecap:
                    return False
                edges[ecnt[0] * 2] = base1 + h1[c]
                edges[ecnt[0] * 2 + 1] = base1 + h1[c - 1]
                ecnt[0] += 1

        # [S1, unofficial] Generate vertical edges
        base0 = base1 - last
        h0 = H[l]
        for c in range(ncells):
            if h0[c] != -1 and h1[c] != -1:
                if ecnt[0] + 1 > ecap:
                    return False
                edges[ecnt[0] * 2] = base0 + h0[c]
                edges[ecnt[0] * 2 + 1] = base1 + h1[c]
                ecnt[0] += 1

        prevy = y
        last = nQEF

    return True

def Sample2(ft, xs, xt, y, y2, nsamples):
    # [S1, unofficial] Evaluates scalar field along y
    return [ft(x, y) for x in _linspace(xs, xt, nsamples)]

def CollectIntersectionEdges2(xs, xt, y1, y2, s1, s2, nsamples, ncells):
    # [S1, unofficial] Identifies cells intersecting isosurface on horizontal edges
    ens = [0] * ncells
    en = [False] * ncells
    for c in range(ncells):
        if s1[c] * s2[c] < 0:
            en[c] = True
            ens[c] = 1 if s2[c] > s1[c] else -1
    return xs, y1, xt, y2, ens, en

def SolveIntersection2(xlow, ylow, xhigh, yhigh, en):
    # [S1, unofficial] Linear interpolation for intersection points on edges
    ix = [0.0] * len(en)
    iy = [0.0] * len(en)
    for c, hit in enumerate(en):
        if hit:
            ix[c] = xlow + (xhigh - xlow) * 0.5
            iy[c] = (ylow + yhigh) / 2.0
    return ix, iy

def SampleGradient2(ix, iy, en):
    # [S1, unofficial] Computes surface normals at intersection points
    nx = [0.0] * len(en)
    ny = [0.0] * len(en)
    for c, hit in enumerate(en):
        if hit:
            nx[c], ny[c] = _compute_normal(ix[c], iy[c])
    return nx, ny

def ConstructQEF2(ix0, iy0, ix1, iy1, nx0, ny0, nx1, ny1, ens0, ens1, ncells, QEF, H):
    # [S1, unofficial] Constructs QEF coefficients and assigns vertex indices
    nQEF = 0
    for c in range(ncells):
        planes = []
        if ix0[c] != 0 or iy0[c] != 0: planes.append((nx0[c], ny0[c], -nx0[c]*ix0[c] - ny0[c]*iy0[c]))
        if ix1[c] != 0 or iy1[c] != 0: planes.append((nx1[c], ny1[c], -nx1[c]*ix1[c] - ny1[c]*iy1[c]))
        if planes:
            H[c] = nQEF
            A = [[p[0], p[1]] for p in planes]
            b = [-p[2] for p in planes]
            QEF[nQEF] = (A, b)
            nQEF += 1
        else:
            H[c] = -1
    return nQEF

def SolveQEF2(QEF, p, start_idx, nQEF):
    # [S1, unofficial] Solves least squares for each cell's QEF
    for i in range(nQEF):
        A, b = QEF[i]
        ATA = [[sum(A[r][c]*A[r][d] for c in range(2)) for d in range(2)] for r in range(2)]
        ATb = [sum(A[r][c]*b[r] for c in range(2)) for r in range(2)]
        det = ATA[0][0]*ATA[1][1] - ATA[0][1]*ATA[1][0]
        if abs(det) > 1e-9:
            vx = (ATA[1][1]*ATb[0] - ATA[0][1]*ATb[1]) / det
            vy = (ATA[0][0]*ATb[1] - ATA[1][0]*ATb[0]) / det
        else:
            vx, vy = 0.0, 0.0
        p[2*(start_idx+i)] = vx
        p[2*(start_idx+i)+1] = vy
```

**Parameters:**
- `ft`: `FT_UNIT_SPHERE` (0) or `FT_HEART` (1) [S1, unofficial].
- `xs`, `xt`, `ys`, `yt`: Domain boundaries [S1, unofficial].
- `n`: Grid resolution in y (and likely x) [S1, unofficial].
- `pcap`, `ecap`: Buffer capacities [S1, unofficial].

**Edge Cases and Pitfalls:**
- Buffer overflow: If `*pcnt + nQEF > pcap` or `*ecnt + 1 > ecap`, the function returns `false` [S1, unofficial].
- Invalid edge indices: Edge generation checks for `-1` to ensure valid vertices exist before creating edges [S1, unofficial].
- Precision: QEF solving may suffer from numerical instability if the Hermite data is degenerate (e.g., parallel planes) [G].

## Subtopics

### [Dual Contouring 2D (CUDA)](3671-dual-contouring-2d-cuda.md)
A CUDA implementation using tiled thread blocks, atomic operations, and parallel prefix sum for parallel processing of grid cells. Choose when high performance on GPU is required.

### [Dual Contouring (2D Grid Implementation)](3764-dual-contouring-2d-grid-implementation.md)
A CPU-based implementation using iterative solvers and explicit grid arrays. Choose for simplicity or when GPU resources are unavailable.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to Use:** Not given in the sources. [S1, unofficial]
- **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
The implementation detailed in [S1, unofficial] is a C++ method for 2D mesh extraction from scalar fields [S1, unofficial].

## Sources
[S1] thebusytypist/cudc, https://github.com/thebusytypist/cudc, fetched 2026-10-26 (unofficial)
