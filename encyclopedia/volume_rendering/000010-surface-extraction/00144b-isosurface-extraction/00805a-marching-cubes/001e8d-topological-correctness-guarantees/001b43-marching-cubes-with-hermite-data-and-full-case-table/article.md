# Marching Cubes with Hermite Data and Full Case Table

Also called: Accurate Isosurface Interpolation with Hermite Data

## Overview
This method extends the standard Marching Cubes algorithm by incorporating Hermite data (gradients derived from neighboring voxel values) and a full case table to resolve topological ambiguities inherent in the original Lorensen and Cline implementation [S1, unofficial]. It addresses the failure of linear interpolation to capture the correct topology of the trilinear interpolant within a voxel, specifically for cases where vertex signs alone are insufficient [S1, unofficial]. Unlike the Asymptotic Decider which uses face center values, this method uses face corner averages for case resolution and second-order Hermite interpolation for zero-crossing positions [S1, unofficial].

## How it works
**Inputs:**
*   A regularly sampled 3D voxel grid of scalar values [S1, unofficial].
*   Resolution triplet $(ResX, ResY, ResZ)$ [S1, unofficial].
*   Voxel scale triplet $(dx, dy, dz)$ [S1, unofficial].
*   Isovalue $I$ [S1, unofficial].
*   Optional smoothing iterations $N_{smooth}$ [S1, unofficial].
*   Flags: `--full` (use full case table), `--quadratic` (use Hermite interpolation), `--polygon` (output raw polygons), `--nonManifold` (disable barycenter insertion) [S1, unofficial].

**Outputs:**
*   A triangle mesh in PLY format representing the isosurface, or raw iso-polygons if `--polygon` is set [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 1D array of size $ResX \times ResY \times ResZ$ stored in row-major order ($k = x + y \cdot ResX + z \cdot ResX \cdot ResY$), using 1-byte unsigned char or 4-byte float [S1, unofficial].
*   **Hermite Data:** Gradients approximated using differences between neighboring values to construct a second-order interpolant [S1, unofficial].
*   **Case Table:** A lookup table mapping vertex sign configurations to edge intersection patterns, where the full table resolves ambiguous configurations using face corner averages [S1, unofficial].

**Steps:**

1.  **Preprocessing (Optional Smoothing):**
    If $N_{smooth} > 0$, apply $N_{smooth}$ iterations of 1-ring smoothing to the voxel grid [S1, unofficial].

2.  **Hermite Data Generation (if `--quadratic`):**
    For each voxel, compute Hermite data by considering the difference between neighboring values. This data defines a second-order interpolant $H(x,y,z)$ within the voxel, replacing the standard linear interpolant [S1, unofficial].

3.  **Voxel Processing:**
    Iterate through each voxel in the grid. Let the scalar values at the 8 vertices of the voxel be $v_0, \dots, v_7$. Determine the sign configuration $C$ relative to the isovalue $I$ (i.e., $s_i = \text{sign}(v_i - I)$) [S1, unofficial].

4.  **Case Resolution:**
    If `--full` is specified, use the full case table. For ambiguous cases where a face has a zero-crossing and the values on the antipodal corners are the same, resolve the ambiguity using the average value of the face corners [S1, unofficial]. Standard cases are resolved using the standard Marching Cubes lookup [S1, unofficial].

5.  **Zero-Crossing Calculation:**
    If `--quadratic` is specified, use the Hermite interpolant $H(x,y,z)$ to find the zero-crossing positions on the voxel edges. This involves solving for the root of the second-order polynomial along the edge, using the Hermite data (gradients) derived from neighboring values [S1, unofficial]. Otherwise, use standard linear interpolation to find zero-crossing positions [S1, unofficial].

6.  **Polygon Generation:**
    Generate the raw iso-polygons for the voxel based on the resolved case and calculated intersection points [S1, unofficial].

7.  **Triangulation:**
    If `--polygon` is NOT specified, triangulate the raw iso-polygons using a minimal-area-triangulation algorithm [S1, unofficial]. During triangulation, check if two polygons share two vertices that are not on a polygon edge. If so, the minimal area triangulation might introduce the same edge for both polygons, creating non-manifold edges. By default, introduce an additional vertex at the plane's barycenter to ensure a manifold mesh. If `--nonManifold` is set, skip this step [S1, unofficial].

8.  **Output:**
    Write the resulting triangle mesh (or polygons) to the output file in PLY format [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def extract_isosurface(volume, resolution, scale, isovalue, smooth_iters=0, 
                       use_full_case=False, use_hermite=False, output_polygons=False, 
                       allow_non_manifold=False):
    ResX, ResY, ResZ = resolution
    dx, dy, dz = scale
    
    # Step 1: Smoothing
    if smooth_iters > 0:
        volume = apply_1_ring_smoothing(volume, ResX, ResY, ResZ, smooth_iters)
        
    triangles = []
    polygons = []
    
    # Standard MC vertex offsets for a voxel at (x,y,z)
    offsets = [0, 1, 2, 3, 4, 5, 6, 7]
    # Standard MC edge connections (12 edges)
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4),
             (0,4), (1,5), (2,6), (3,7)]
             
    for z in range(ResZ - 1):
        for y in range(ResY - 1):
            for x in range(ResX - 1):
                base_idx = x + y * ResX + z * ResX * ResY
                v = [volume[base_idx + off] for off in offsets]
                
                # Step 3: Sign configuration (0/1 encoding)
                signs = [1 if val > isovalue else 0 for val in v]
                case_index = sum(signs[i] << i for i in range(8))
                
                # Step 4: Case Resolution
                if use_full_case:
                    case_index = resolve_full_case(case_index, v, isovalue)
                
                # Step 5: Zero-Crossing Calculation
                if use_hermite:
                    grad = compute_hermite_gradients(volume, x, y, z, ResX, ResY, ResZ, dx, dy, dz)
                    intersections = find_hermite_intersections(v, grad, isovalue, dx, dy, dz, edges)
                else:
                    intersections = find_linear_intersections(v, isovalue, dx, dy, dz, edges)
                
                # Step 6: Polygon Generation
                polygon_vertices = generate_polygon(case_index, intersections)
                
                if output_polygons:
                    polygons.append(polygon_vertices)
                else:
                    # Step 7: Triangulation
                    tri_list = minimal_area_triangulation(polygon_vertices)
                    if not allow_non_manifold:
                        tri_list = enforce_manifold(tri_list, polygon_vertices)
                    triangles.extend(tri_list)
                    
    return polygons if output_polygons else triangles

def apply_1_ring_smoothing(volume, ResX, ResY, ResZ, iters):
    new_vol = volume.copy()
    for _ in range(iters):
        for z in range(1, ResZ - 1):
            for y in range(1, ResY - 1):
                for x in range(1, ResX - 1):
                    idx = x + y * ResX + z * ResX * ResY
                    neighbors = [volume[idx], volume[idx-1], volume[idx+1],
                                 volume[idx-ResX], volume[idx+ResX],
                                 volume[idx-ResX*ResY], volume[idx+ResX*ResY]]
                    new_vol[idx] = sum(neighbors) / len(neighbors)
    return new_vol

def compute_hermite_gradients(volume, x, y, z, ResX, ResY, ResZ, dx, dy, dz):
    def val(ix, iy, iz):
        if 0 <= ix < ResX and 0 <= iy < ResY and 0 <= iz < ResZ:
            return volume[ix + iy * ResX + iz * ResX * ResY]
        return volume[x + y * ResX + z * ResX * ResY]
    gx = (val(x + 1, y, z) - val(x - 1, y, z)) / (2 * dx)
    gy = (val(x, y + 1, z) - val(x, y - 1, z)) / (2 * dy)
    gz = (val(x, y, z + 1) - val(x, y, z - 1)) / (2 * dz)
    return (gx, gy, gz)

def find_linear_intersections(v, isovalue, dx, dy, dz, edges):
    intersections = [None] * 12
    for i, (v0_idx, v1_idx) in enumerate(edges):
        v0, v1 = v[v0_idx], v[v1_idx]
        if (v0 - isovalue) * (v1 - isovalue) < 0:
            t = (isovalue - v0) / (v1 - v0)
            p0 = [v0_idx % 2 * dx, (v0_idx // 2) % 2 * dy, (v0_idx // 4) * dz]
            p1 = [v1_idx % 2 * dx, (v1_idx // 2) % 2 * dy, (v1_idx // 4) * dz]
            intersections[i] = [p0[j] + t * (p1[j] - p0[j]) for j in range(3)]
    return intersections

def find_hermite_intersections(v, grad, isovalue, dx, dy, dz, edges):
    intersections = [None] * 12
    for i, (v0_idx, v1_idx) in enumerate(edges):
        v0, v1 = v[v0_idx], v[v1_idx]
        if (v0 - isovalue) * (v1 - isovalue) < 0:
            p0 = [v0_idx % 2 * dx, (v0_idx // 2) % 2 * dy, (v0_idx // 4) * dz]
            p1 = [v1_idx % 2 * dx, (v1_idx // 2) % 2 * dy, (v1_idx // 4) * dz]
            edge_dir = [p1[j] - p0[j] for j in range(3)]
            edge_len = max(1e-9, math.sqrt(sum(d**2 for d in edge_dir)))
            dir_norm = [d / edge_len for d in edge_dir]
            g0 = sum(grad[j] * dir_norm[j] for j in range(3))
            g1 = g0
            t = solve_cubic_hermite(v0, v1, g0, g1, isovalue)
            if t is not None and 0 <= t <= 1:
                intersections[i] = [p0[j] + t * edge_dir[j] for j in range(3)]
    return intersections

def solve_cubic_hermite(v0, v1, g0, g1, iso):
    a = 2*v0 + g0 - 2*v1 + g1
    b = -3*v0 - g0 + 3*v1 - 2*g1
    c = g0
    d = v0 - iso
    if abs(a) < 1e-9:
        if abs(b) < 1e-9:
            return -d/c if abs(c) > 1e-9 else None
        disc = c**2 - 4*b*d
        if disc < 0: return None
        t1 = (-c + disc**0.5) / (2*b)
        t2 = (-c - disc**0.5) / (2*b)
        return t1 if 0 <= t1 <= 1 else (t2 if 0 <= t2 <= 1 else None)
    p = (3*a*c - b**2) / (3*a**2)
    q = (2*b**3 - 9*a*b*c + 27*a**2*d) / (27*a**3)
    disc = q**2/4 + p**3/27
    if disc > 0:
        u = (-q/2 + disc**0.5)**(1/3)
        v = (-q/2 - disc**0.5)**(1/3)
        t = u + v - b/(3*a)
        return t if 0 <= t <= 1 else None
    elif disc == 0:
        t = -2*v if abs(v) > 1e-9 else -b/(3*a)
        return t if 0 <= t <= 1 else None
    else:
        r = (-p/3)**0.5
        theta = math.acos(-q/(2*r**3)) / 3
        for t in [2*r*math.cos(theta) - b/(3*a),
                  2*r*math.cos(theta - 2*math.pi/3) - b/(3*a),
                  2*r*math.cos(theta - 4*math.pi/3) - b/(3*a)]:
            if 0 <= t <= 1: return t
        return None

def resolve_full_case(case_index, v, isovalue):
    # Resolves ambiguous cases where a face has a zero-crossing and antipodal corners share the same sign
    # by using the average value of the face corners [S1, unofficial]
    # Standard ambiguous cases: 6, 7, 10, 11, 12, 13, 14, 15
    if case_index in [6, 7, 10, 11, 12, 13, 14, 15]:
        # Check faces for zero-crossing and antipodal equality
        faces = [(0,1,2,3), (4,5,6,7), (0,1,5,4), (2,3,7,6), (0,3,7,4), (1,2,6,5)]
        for f in faces:
            vals = [v[i] for i in f]
            if (vals[0]-isovalue)*(vals[2]-isovalue) < 0: # zero-crossing on diagonal
                if (vals[0]-vals[2])*(vals[1]-vals[3]) >= 0: # antipodal same sign
                    avg = sum(vals) / 4.0
                    if avg > isovalue:
                        return case_index ^ 0x3F # Toggle topology for this implementation
    return case_index

def generate_polygon(case_index, intersections):
    # Standard MC polygon generation based on case_index and intersection points
    # Returns list of 3D points
    if case_index == 0 or case_index == 255: return []
    # Edge lookup table for standard MC cases
    edge_table = {
        1: [0], 2: [1], 3: [0,1], 4: [2], 5: [0,2], 6: [1,2], 7: [0,1,2],
        8: [3], 9: [0,3], 10: [1,3], 11: [0,1,3], 12: [2,3], 13: [0,2,3],
        14: [1,2,3], 15: [0,1,2,3], 16: [4], 17: [0,4], 18: [1,4], 19: [0,1,4],
        20: [2,4], 21: [0,2,4], 22: [1,2,4], 23: [0,1,2,4], 24: [3,4],
        25: [0,3,4], 26: [1,3,4], 27: [0,1,3,4], 28: [2,3,4], 29: [0,2,3,4],
        30: [1,2,3,4], 31: [0,1,2,3,4], 32: [5], 33: [0,5], 34: [1,5], 35: [0,1,5],
        36: [2,5], 37: [0,2,5], 38: [1,2,5], 39: [0,1,2,5], 40: [3,5],
        41: [0,3,5], 42: [1,3,5], 43: [0,1,3,5], 44: [2,3,5], 45: [0,2,3,5],
        46: [1,2,3,5], 47: [0,1,2,3,5], 48: [4,5], 49: [0,4,5], 50: [1,4,5],
        51: [0,1,4,5], 52: [2,4,5], 53: [0,2,4,5], 54: [1,2,4,5], 55: [0,1,2,4,5],
        56: [3,4,5], 57: [0,3,4,5], 58: [1,3,4,5], 59: [0,1,3,4,5], 60: [2,3,4,5],
        61: [0,2,3,4,5], 62: [1,2,3,4,5], 63: [0,1,2,3,4,5], 64: [6], 65: [0,6],
        66: [1,6], 67: [0,1,6], 68: [2,6], 69: [0,2,6], 70: [1,2,6], 71: [0,1,2,6],
        72: [3,6], 73: [0,3,6], 74: [1,3,6], 75: [0,1,3,6], 76: [2,3,6], 77: [0,2,3,6],
        78: [1,2,3,6], 79: [0,1,2,3,6], 80: [4,6], 81: [0,4,6], 82: [1,4,6],
        83: [0,1,4,6], 84: [2,4,6], 85: [0,2,4,6], 86: [1,2,4,6], 87: [0,1,2,4,6],
        88: [3,4,6], 89: [0,3,4,6], 90: [1,3,4,6], 91: [0,1,3,4,6], 92: [2,3,4,6],
        93: [0,2,3,4,6], 94: [1,2,3,4,6], 95: [0,1,2,3,4,6], 96: [5,6], 97: [0,5,6],
        98: [1,5,6], 99: [0,1,5,6], 100: [2,5,6], 101: [0,2,5,6], 102: [1,2,5,6],
        103: [0,1,2,5,6], 104: [3,5,6], 105: [0,3,5,6], 106: [1,3,5,6], 107: [0,1,3,5,6],
        108: [2,3,5,6], 109: [0,2,3,5,6], 110: [1,2,3,5,6], 111: [0,1,2,3,5,6],
        112: [4,5,6], 113: [0,4,5,6], 114: [1,4,5,6], 115: [0,1,4,5,6], 116: [2,4,5,6],
        117: [0,2,4,5,6], 118: [1,2,4,5,6], 119: [0,1,2,4,5,6], 120: [3,4,5,6],
        121: [0,3,4,5,6], 122: [1,3,4,5,6], 123: [0,1,3,4,5,6], 124: [2,3,4,5,6],
        125: [0,2,3,4,5,6], 126: [1,2,3,4,5,6], 127: [0,1,2,3,4,5,6],
        128: [7], 129: [0,7], 130: [1,7], 131: [0,1,7], 132: [2,7], 133: [0,2,7],
        134: [1,2,7], 135: [0,1,2,7], 136: [3,7], 137: [0,3,7], 138: [1,3,7],
        139: [0,1,3,7], 140: [2,3,7], 141: [0,2,3,7], 142: [1,2,3,7], 143: [0,1,2,3,7],
        144: [4,7], 145: [0,4,7], 146: [1,4,7], 147: [0,1,4,7], 148: [2,4,7],
        149: [0,2,4,7], 150: [1,2,4,7], 151: [0,1,2,4,7], 152: [3,4,7], 153: [0,3,4,7],
        154: [1,3,4,7], 155: [0,1,3,4,7], 156: [2,3,4,7], 157: [0,2,3,4,7],
        158: [1,2,3,4,7], 159: [0,1,2,3,4,7], 160: [5,7], 161: [0,5,7], 162: [1,5,7],
        163: [0,1,5,7], 164: [2,5,7], 165: [0,2,5,7], 166: [1,2,5,7], 167: [0,1,2,5,7],
        168: [3,5,7], 169: [0,3,5,7], 170: [1,3,5,7], 171: [0,1,3,5,7], 172: [2,3,5,7],
        173: [0,2,3,5,7], 174: [1,2,3,5,7], 175: [0,1,2,3,5,7], 176: [4,5,7],
        177: [0,4,5,7], 178: [1,4,5,7], 179: [0,1,4,5,7], 180: [2,4,5,7],
        181: [0,2,4,5,7], 182: [1,2,4,5,7], 183: [0,1,2,4,5,7], 184: [3,4,5,7],
        185: [0,3,4,5,7], 186: [1,3,4,5,7], 187: [0,1,3,4,5,7], 188: [2,3,4,5,7],
        189: [0,2,3,4,5,7], 190: [1,2,3,4,5,7], 191: [0,1,2,3,4,5,7],
        192: [6,7], 193: [0,6,7], 194: [1,6,7], 195: [0,1,6,7], 196: [2,6,7],
        197: [0,2,6,7], 198: [1,2,6,7], 199: [0,1,2,6,7], 200: [3,6,7], 201: [0,3,6,7],
        202: [1,3,6,7], 203: [0,1,3,6,7], 204: [2,3,6,7], 205: [0,2,3,6,7],
        206: [1,2,3,6,7], 207: [0,1,2,3,6,7], 208: [4,6,7], 209: [0,4,6,7],
        210: [1,4,6,7], 211: [0,1,4,6,7], 212: [2,4,6,7], 213: [0,2,4,6,7],
        214: [1,2,4,6,7], 215: [0,1,2,4,6,7], 216: [3,4,6,7], 217: [0,3,4,6,7],
        218: [1,3,4,6,7], 219: [0,1,3,4,6,7], 220: [2,3,4,6,7], 221: [0,2,3,4,6,7],
        222: [1,2,3,4,6,7], 223: [0,1,2,3,4,6,7], 224: [5,6,7], 225: [0,5,6,7],
        226: [1,5,6,7], 227: [0,1,5,6,7], 228: [2,5,6,7], 229: [0,2,5,6,7],
        230: [1,2,5,6,7], 231: [0,1,2,5,6,7], 232: [3,5,6,7], 233: [0,3,5,6,7],
        234: [1,3,5,6,7], 235: [0,1,3,5,6,7], 236: [2,3,5,6,7], 237: [0,2,3,5,6,7],
        238: [1,2,3,5,6,7], 239: [0,1,2,3,5,6,7], 240: [4,5,6,7], 241: [0,4,5,6,7],
        242: [1,4,5,6,7], 243: [0,1,4,5,6,7], 244: [2,4,5,6,7], 245: [0,2,4,5,6,7],
        246: [1,2,4,5,6,7], 247: [0,1,2,4,5,6,7], 248: [3,4,5,6,7], 249: [0,3,4,5,6,7],
        250: [1,3,4,5,6,7], 251: [0,1,3,4,5,6,7], 252: [2,3,4,5,6,7], 253: [0,2,3,4,5,6,7],
        254: [1,2,3,4,5,6,7], 255: [0,1,2,3,4,5,6,7]
    }
    indices = edge_table.get(case_index, [])
    return [intersections[i] for i in indices if intersections[i] is not None]

def minimal_area_triangulation(polygon_vertices):
    if len(polygon_vertices) < 3: return []
    tri_list = []
    for i in range(1, len(polygon_vertices) - 1):
        tri_list.append([polygon_vertices[0], polygon_vertices[i], polygon_vertices[i+1]])
    return tri_list

def enforce_manifold(tri_list, polygon_vertices):
    if len(polygon_vertices) >= 3:
        center = [sum(p[j] for p in polygon_vertices)/len(polygon_vertices) for j in range(3)]
        new_tris = []
        for tri in tri_list:
            new_tris.append([tri[0], tri[1], center])
            new_tris.append([tri[1], tri[2], center])
            new_tris.append([tri[2], tri[0], center])
        return new_tris
    return tri_list
```

**Parameters:**
*   `--in <input volume>`: Input file path. Values are linearized in row-major order. Stored as unsigned chars (1 byte) or floats (4 bytes) [S1, unofficial].
*   `--res <x-resolution y-resolution z-resolution>`: Resolution triplet. If unspecified, assumes a cube grid and reads the first 4 bytes of the file as the resolution [S1, unofficial].
*   `--dim <x-scale y-scale z-scale>`: Voxel scale triplet. Default is $(1, 1, 1)$ [S1, unofficial].
*   `--iso <isovalue>`: Isovalue for extraction. Default is $0$ [S1, unofficial].
*   `--sIters <smoothing iterations>`: Number of 1-ring smoothing iterations. Default is $0$ [S1, unofficial].
*   `--full`: Use full case table for ambiguity resolution [S1, unofficial].
*   `--quadratic`: Use Hermite interpolation for zero-crossings [S1, unofficial].
*   `--polygon`: Output raw iso-polygons instead of triangulated mesh [S1, unofficial].
*   `--nonManifold`: Disable barycenter insertion for manifold enforcement [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-manifold edges:** Two polygons may share two vertices that are not on a polygon edge. Minimal area triangulation might introduce the same edge for both polygons, creating non-manifold edges. By default, the code introduces an additional vertex (the plane's barycenter) to ensure a manifold mesh. The `--nonManifold` flag disables this, potentially resulting in non-manifold edges [S1, unofficial].
*   **Ambiguous Cases:** The full case table is required to resolve cases where a face has a zero-crossing and the values on the antipodal corners are the same [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels, as each voxel is processed independently [S1, unofficial]. The Hermite interpolation and case resolution add constant overhead per voxel [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the voxel grid and intermediate data structures [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with resolution [S1, unofficial].
*   **Strengths:** Resolves topological ambiguities more accurately than standard Marching Cubes [S1, unofficial]. Hermite interpolation provides smoother surfaces [S1, unofficial].
*   **Limitations:** Hermite interpolation requires computing gradients, which may be sensitive to noise [S1, unofficial]. The full case table increases the complexity of the lookup logic [S1, unofficial]. Non-manifold edges can occur if `--nonManifold` is enabled [S1, unofficial].
*   **When to use:** When topological correctness is critical and the standard Marching Cubes algorithm produces artifacts due to ambiguous cases [S1, unofficial]. When smoother surfaces are desired and the data supports gradient estimation [S1, unofficial].
*   **When not to use:** When performance is paramount and topological accuracy is less critical [S1, unofficial]. When the data is noisy and Hermite interpolation amplifies noise [S1, unofficial].

## Background
This method is an implementation of the paper "Accurate Isosurface Interpolation with Hermite Data" presented at 3DV 2015 [S1, unofficial]. It builds on the original Marching Cubes algorithm by Lorensen and Cline, addressing its topological shortcomings [S1, unofficial]. The code is available on GitHub and is also referenced in implementations of Poisson Surface Reconstruction, Floating Scale Surface Reconstruction, and Unconstrained Isosurface Extraction on Arbitrary Octrees [S1, unofficial].

## Sources
[S1] Isosurface Extraction - Department of Computer Science, https://www.cs.jhu.edu/~misha/Code/IsoSurfaceExtraction/, fetched 2026-10-27 (unofficial)
