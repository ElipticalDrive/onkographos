# Dodecahedron Subdivision Normal Quantization

Also called: Static Normal Vector Quantizer (Dodecahedron Subdivision)

## Overview
A static method for generating a fixed set of normal vector directions by tessellating a unit sphere using a subdivided regular dodecahedron [S1]. It solves directional aliasing in volume rendering by providing a nearly uniform distribution of 240 quantized normal vectors [S1][S2, unofficial]. It sets itself apart from simpler polyhedra by avoiding uneven directional distribution and clustering artifacts [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A continuous 3D gradient vector $\mathbf{g}$ (or any direction vector).
*   **Output:** A quantized normal vector $\mathbf{n}_q$ from a predefined set of 240 unit vectors.

**Data Structures:**
*   **Quantization Table:** A static array of 240 precomputed unit vectors [S1]. These vectors correspond to the centers of gravity of the 240 triangles in the tessellated sphere [S1].

**Steps:**
1.  **Generate Base Geometry:** Start with a regular dodecahedron [S1].
2.  **Initial Tessellation:** Subdivide the dodecahedron into 60 triangles by triangulating each of the 12 pentagonal faces uniformly [S1][S2, unofficial].
3.  **Recursive Subdivision:** Subdivide each of the 60 triangles into four smaller triangles using a four-split operation [S1][S2, unofficial].
4.  **Compute Centers:** Calculate the center of gravity (centroid) for each of the 240 triangles [S1].
5.  **Quantization:** For any gradient vector falling into one of these triangles, quantize it to the center of gravity of that respective triangle [S1].

**Parameters:**
*   **Total Normal Vectors:** 240, derived from $60 \times 4$ triangles [S1].
*   **Angular Resolution:** The angle between two adjacent normals is approximately 23 degrees [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Directional Aliasing:** If the number of vectors is insufficient, the resulting image exhibits strong "directional aliasing" [S1].
*   **Hardware Limits:** Hardware typically supports color maps having 256 entries; the standard quantizer only uses 240 of these [S1].
*   **Static Nature:** The method is static and data-independent, unlike iterative optimization techniques based on Simulated Annealing which can generate a better and data-dependent distribution of normal vectors [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_dodecahedron_normals():
    """
    Generates the 240 normal vectors by tessellating a dodecahedron.
    Returns a list of 240 unit vectors.
    """
    phi = (1 + math.sqrt(5)) / 2
    # 20 vertices of a regular dodecahedron
    verts = [
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
        (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
        (0, 1/phi, phi), (0, 1/phi, -phi), (0, -1/phi, phi), (0, -1/phi, -phi),
        (1/phi, phi, 0), (1/phi, -phi, 0), (-1/phi, phi, 0), (-1/phi, -phi, 0),
        (phi, 0, 1/phi), (phi, 0, -1/phi), (-phi, 0, 1/phi), (-phi, 0, -1/phi)
    ]
    # 12 pentagonal faces (indices into verts)
    faces = [
        (0, 8, 12, 16, 4), (0, 16, 17, 1, 9), (0, 9, 10, 2, 13), (1, 17, 18, 5, 11),
        (1, 11, 9, 0, 8), (2, 10, 11, 3, 14), (2, 14, 15, 6, 13), (3, 15, 19, 7, 18),
        (3, 18, 11, 2, 10), (4, 12, 13, 6, 5), (4, 5, 19, 18, 16), (5, 19, 7, 15, 14)
    ]

    def normalize(v):
        norm = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
        if norm == 0: return (0, 0, 0)
        return (v[0]/norm, v[1]/norm, v[2]/norm)

    triangles = []
    for face in faces:
        v0, v1, v2, v3, v4 = face
        # Fan triangulation from v0 yields 5 triangles per pentagon
        triangles.append((v0, v1, v2))
        triangles.append((v0, v2, v3))
        triangles.append((v0, v3, v4))

    subdivided_triangles = []
    for tri in triangles:
        v0, v1, v2 = tri
        p0, p1, p2 = verts[v0], verts[v1], verts[v2]
        m01 = normalize((p0[0]+p1[0], p0[1]+p1[1], p0[2]+p1[2]))
        m12 = normalize((p1[0]+p2[0], p1[1]+p2[1], p1[2]+p2[2]))
        m20 = normalize((p2[0]+p0[0], p2[1]+p0[1], p2[2]+p0[2]))
        subdivided_triangles.append((p0, m01, m20))
        subdivided_triangles.append((m01, p1, m12))
        subdivided_triangles.append((m20, m12, p2))
        subdivided_triangles.append((m01, m12, m20))

    normals = []
    for tri in subdivided_triangles:
        p0, p1, p2 = tri
        centroid = ((p0[0]+p1[0]+p2[0])/3.0, (p0[1]+p1[1]+p2[1])/3.0, (p0[2]+p1[2]+p2[2])/3.0)
        normals.append(normalize(centroid))
    return normals

def quantize_normal(vector, normals_table):
    best_idx = -1
    max_dot = -math.inf
    for i, n in enumerate(normals_table):
        dot = vector[0]*n[0] + vector[1]*n[1] + vector[2]*n[2]
        if dot > max_dot:
            max_dot = dot
            best_idx = i
    return normals_table[best_idx]
```

## Subtopics

### [Gradient Quantization via Polyhedron Tesselation](6591-gradient-quantization-via-polyhedron-tesselation.md)
Gradient Quantization via Polyhedron Tesselation quantizes the 3D gradient direction space into a finite set of unit vectors by tessellating a unit sphere with triangles derived from an icosahedron and its dual, the dodecahedron. It solves the problem of uneven distribution of normal vectors for directional lighting in volume rendering, which arises when using simpler polyhedra like the octahedron. It sets itself apart from octahedron-based methods by using triangles that are more nearly planar and undergo less distortion during subdivision, avoiding the retention of 90° angles that cause uneven gradient distribution.

### Point-Based Data Encoding with Quantized Normals
A storage scheme for voxel data that reduces file size by quantizing surface normals to 240 discrete directions and storing positions relative to the first valid point [S2, unofficial]. It quantizes normals using the 240 points generated by the dodecahedron subdivision method [S2, unofficial]. It stores point positions relative to the first valid point, determining the number of bytes per dimension based on the bounding box size of all valid data-points [S2, unofficial]. It stores only the number of points for each z-plane, with the z-value given implicitly, followed by the x- and y-coordinates of the corresponding points [S2, unofficial]. The worst-case storage is calculated as:
$$ \text{Storage} \approx (\#colors \times \#slices \times \text{sizeof(counter)}) + (\#points \times 1 \text{ byte normal}) + (\#points \times 3 \text{ bytes xy}) \text{ bytes} $$
For example, with 255 colors, 4096 slices, and $4096^3$ points, this equals approximately 256 Gigabytes [S2, unofficial]. A pitfall is that background noise in datasets can inflate histogram counts and storage requirements; this is handled by using background-images to zero out histogram entries for background colors before encoding [S2, unofficial].

## Operating characteristics
*   **Lookup:** Quantization lookup uses a fixed table of 240 vectors [S1].
*   **Memory Complexity:** The quantization table requires storage for 240 vectors [S1].
*   **Measured Performance:** In a point-based encoding scheme, using 1 byte for the normal index reduces the per-voxel overhead compared to storing full 3-byte normals [S2, unofficial].
*   **Strengths:** Provides a nearly uniform distribution of normals, reducing directional aliasing compared to octahedral quantization [S1][S2, unofficial]. Simple to implement and static.
*   **Limitations:** Static distribution may not be optimal for all datasets. 240 vectors may cause visible aliasing in high-resolution renders if insufficient [S1].
*   **When to use:** When a static, uniform normal quantization is sufficient [S1]. Hardware typically supports 256-entry color maps, leaving 6 entries unused [S1].
*   **When not to use:** When data-dependent optimization is required for better visual quality (use Simulated Annealing variant) [S1].

## Background
The method originates from interactive volume rendering research [S1][S2, unofficial]. It was introduced as a static normal vector quantizer to minimize directional aliasing artifacts in volume rendering [S1]. The approach was compared to octahedral quantization, noting the superior uniformity of the dodecahedron-based tessellation [S1][S2, unofficial]. It is used in data encoding and storage schemes for voxel data to reduce file size [S2, unofficial].

## Sources
[S1] Interactive Volume Rendering Using 3D Texture-Mapping ..., https://web.cs.ucdavis.edu/~okreylos/PhDStudies/Winter2000/TextureMapping.html, fetched 2026-10-27
[S2] Interactive Visualization of Very Large Datasets Using an Out-of-Core Point-based Approach, https://core.ac.uk/download/484268453.pdf, fetched 2026-10-27 (unofficial)
