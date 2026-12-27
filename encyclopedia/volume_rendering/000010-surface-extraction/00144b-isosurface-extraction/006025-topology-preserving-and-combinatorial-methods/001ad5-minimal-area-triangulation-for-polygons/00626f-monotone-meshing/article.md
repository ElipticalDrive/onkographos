# Monotone Meshing

Also called: Monotone Triangulation, Polygon Triangulation via Monotone Decomposition

## Overview
Monotone meshing is a surface extraction method that treats voxel boundary generation as a standard computational geometry problem: polygon triangulation [S1, unofficial]. It decomposes the complex, potentially non-simple polygons formed by voxel contours into monotone sub-polygons and then triangulates them [S1, unofficial]. It differs from its sibling [Merging Triangulations](3936-merging-triangulations.md) and [Fuchs-Kedem-Uselton Contour Method](1780-fuchs-kedem-uselton-contour-method.md) by explicitly leveraging sweep-line monotone decomposition to handle non-simple polygons (polygons with holes or self-intersections) that arise in voxel marching, whereas simpler methods often assume simple convexity or use different decomposition strategies [S1, unofficial]. It builds on [Minimal Area Triangulation for Polygons](859-minimal-area-triangulation-for-polygons.md) by providing the triangulation step for the decomposed polygons [S1, unofficial].

## How it works
**Inputs:** A 3D scalar volume $V$ and an isovalue $I$ [S1, unofficial].
**Outputs:** A set of triangles representing the isosurface [S1, unofficial].

**Data Structures:**
- `frontier`: A list of active polygon objects. Each polygon $p$ has fields: `bottom_right` (x-coordinate of the rightmost processed vertex), `type` (boolean, indicating orientation/phase), and `vertices` (list of $(x, y)$ points) [S1, unofficial].
- `runs`: A list of run-length encoded segments on the current scan line. Each run $r$ has fields: `start_x`, `end_x`, and `type` (boolean) [S1, unofficial].

**Algorithm Steps:**
The method processes the volume slice-by-slice (or layer-by-layer) [S1, unofficial]. For each 2D slice containing the isosurface intersection:

1. **Scan Line Processing:** Iterate through each horizontal scan line $y$ in the slice [S1, unofficial].
2. **Run-Length Encoding:** Identify contiguous segments of voxels where the scalar value crosses the isovalue $I$ [S1, unofficial]. Encode these as `runs` [G]. A run $r$ is defined by its x-interval $[start_x, end_x]$ and a `type` (e.g., entering or exiting the surface region) [S1, unofficial].
3. **Monotone Decomposition via Sweep Line:** Maintain a `frontier` of open polygons and a `polygons` list for closed ones [S1, unofficial]. Initialize both to empty [S1, unofficial].
    - Let $pf$ be a pointer to the current polygon in `frontier` [S1, unofficial].
    - Let $pr$ be a pointer to the current run in `runs` [S1, unofficial].
    - While $pf$ and $pr$ are not at the end of their respective lists:
        - Let $r = runs[pr]$ and $p = frontier[pf]$ [S1, unofficial].
        - **Case 1: Merge.** If $r$ overlaps with the bottom of $p$ and $r.type == p.type$:
            - Merge $r$ into $p$ (extend $p$'s geometry) [S1, unofficial].
            - Increment $pr$ and $pf$ and continue [S1, unofficial].
        - **Case 2: Close Polygon.** If the end of $r$ is past the bottom-right corner of $p$ (i.e., $r.end_x > p.bottom\_right$):
            - Close off polygon $p$ (finalize its geometry) [S1, unofficial].
            - Remove $p$ from `frontier` [S1, unofficial].
            - Increment $pf$ [S1, unofficial].
        - **Case 3: New Polygon.** If the bottom end of $p$ is past the end of $r$ (i.e., $p.bottom\_right > r.end_x$):
            - Turn $r$ into a new monotone polygon [S1, unofficial].
            - Increment $pr$ [S1, unofficial].
    - **Finalization:** Close off all remaining polygons on the `frontier` list [S1, unofficial].
4. **Triangulation:** For each resulting monotone polygon, apply a linear-time triangulation algorithm (e.g., using a stack-based approach for monotone polygons) to generate triangles [S1, unofficial].
5. **Assembly:** Collect all triangles from all slices to form the final mesh [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def monotone_meshing(volume, isovalue):
    all_triangles = []
    # Process each 2D slice (z-layer)
    for z in range(volume.depth):
        frontier = []  # Active polygons: {'bottom_right': float, 'type': bool, 'vertices': []}
        polygons = []  # Closed polygons for this slice
        
        # Process each scan line (y-row)
        for y in range(volume.height):
            # Run-length encode the intersection of the isosurface with this row [G]
            runs = run_length_encode_row(volume, x_start=0, x_end=volume.width, y=y, z=z, isovalue=isovalue)
            
            pf = 0  # Pointer to frontier
            pr = 0  # Pointer to runs
            
            while pf < len(frontier) and pr < len(runs):
                r = runs[pr]
                p = frontier[pf]
                
                # Check if run overlaps with polygon's current bottom edge and types match
                overlaps = (r['start_x'] <= p['bottom_right'] + 1e-9) and \
                           (r['end_x'] > p['vertices'][-1][0] if p['vertices'] else True)
                
                # Case 1: Merge run into existing polygon if types match and overlap
                if overlaps and r['type'] == p['type']:
                    p['vertices'].append((r['end_x'], y))
                    p['bottom_right'] = r['end_x']
                    pf += 1
                    pr += 1
                    continue
                
                # Case 2: Run extends past the polygon's bottom-right, close polygon
                if r['end_x'] > p['bottom_right']:
                    polygons.append(p)
                    frontier.pop(pf)
                    # pf index stays same (points to next element), pr moves
                    pr += 1
                    continue
                
                # Case 3: Polygon extends past the run, start new polygon
                if p['bottom_right'] > r['end_x']:
                    new_poly = {'bottom_right': r['end_x'], 'type': r['type'], 
                                'vertices': [(r['start_x'], y), (r['end_x'], y)]}
                    frontier.append(new_poly)
                    pr += 1
                    # pf stays same to compare next run with current polygon
            
            # Close off all remaining polygons on the frontier
            for p in frontier:
                polygons.append(p)
            frontier = []
        
        # Triangulate all closed polygons from this slice
        for p in polygons:
            all_triangles.extend(triangulate_monotone_polygon(p))
            
    return all_triangles

def run_length_encode_row(volume, x_start, x_end, y, z, isovalue):
    """
    Returns a list of run dicts with start_x, end_x, and type.
    Type indicates the phase of the contour (e.g., 0 for entering, 1 for exiting).
    Implementation detail: [G] Standard voxel marching logic to find intervals where
    the scalar field crosses isovalue.
    """
    runs = []
    in_run = False
    run_start = 0
    run_type = 0
    for x in range(x_start, x_end):
        crosses = volume[x, y, z] >= isovalue
        if crosses != in_run:
            if in_run:
                runs.append({'start_x': run_start, 'end_x': x, 'type': run_type})
            in_run = crosses
            run_start = x
            run_type = 1 if crosses else 0
    if in_run:
        runs.append({'start_x': run_start, 'end_x': x_end, 'type': run_type})
    return runs

def triangulate_monotone_polygon(polygon):
    """
    Triangulates a monotone polygon in linear time.
    Implementation detail: [G] Standard algorithm using a stack to process vertices
    from top to bottom, handling left/right chains separately.
    """
    vertices = polygon['vertices']
    if len(vertices) < 3:
        return []
    triangles = []
    # Split into left and right chains based on x-coordinates
    left_chain = []
    right_chain = []
    for v in vertices:
        if v[0] <= vertices[0][0]:
            left_chain.append(v)
        else:
            right_chain.append(v)
    left_chain.reverse()
    # Standard monotone triangulation stack logic [G]
    stack = []
    stack.append(left_chain[0])
    for v in right_chain:
        while len(stack) > 1 and cross_product(stack[-2], stack[-1], v) <= 0:
            triangles.append((stack[-2], stack[-1], v))
            stack.pop()
        stack.append(v)
    return triangles

def cross_product(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
```

**Parameters:**
- `isovalue`: The scalar threshold for surface extraction. Typical values depend on the data range [S1, unofficial].
- `volume`: The input 3D grid [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Non-simple Polygons:** The method is designed to handle non-simple polygons (with holes), which are common in voxel marching [S1, unofficial]. Standard triangulation algorithms may fail on these without decomposition [S1, unofficial].
- **Precision:** Floating-point comparisons for `bottom_right` and `end_x` must be robust to avoid incorrect merging or closing of polygons [S1, unofficial].
- **Performance:** The implementation in the source was in JavaScript, which may introduce overhead and subtle bugs (e.g., silent out-of-bounds accesses) that affect performance benchmarks [S1, unofficial].

## Operating characteristics
**Time Complexity:** The monotone decomposition step is generally $O(n \log n)$ for general polygons, but for voxel marching, the sweep-line adaptation can be more efficient, potentially approaching $O(n)$ per slice where $n$ is the number of voxels or vertices [S1, unofficial]. Triangulation of monotone polygons is $O(n)$ [S1, unofficial].
**Memory Complexity:** Linear in the number of vertices in the slice [S1, unofficial].
**Measured Performance:** In a benchmark on a $65 \times 65 \times 65$ volume with frequency 10, Monotone meshing took 297.60ms, producing 209,838 vertices and 113,559 faces [S1, unofficial]. Greedy meshing took 198.30ms, producing 213,452 vertices and 53,363 faces [S1, unofficial].
**Strengths:** Produces a triangulated mesh directly, which is often required for rendering [S1, unofficial]. Handles complex, non-simple polygons robustly [S1, unofficial].
**Limitations:** Slower than greedy meshing in benchmarks due to higher algorithmic complexity and more work per triangle [S1, unofficial]. Generates triangles instead of quads, which may be less efficient for some rendering pipelines [S1, unofficial].
**When to use:** When a triangulated mesh is required and the geometry is complex enough that simple convex decomposition fails [S1, unofficial].
**When not to use:** When performance is critical and quads are acceptable (use Greedy Meshing) [S1, unofficial].

## Background
Monotone meshing was proposed as an efficient alternative to greedy meshing for Minecraft-type voxel meshing [S1, unofficial]. It draws inspiration from computational geometry techniques, specifically the monotone decomposition algorithm by Fournier et al [S1, unofficial]. The method was discussed in a blog post by 0fps in July 2012, which explored optimizing voxel meshing using standard polygon triangulation methods [S1, unofficial].

## Sources
[S1] July 2012 – 0 FPS, https://0fps.net/2012/07/, fetched 2026-10-30 (unofficial)
