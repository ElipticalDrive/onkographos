# GPU Isosurface Raycasting of FCC Datasets

Also called: 6-Direction Cubic Box-Spline on FCC Lattice, FCC Box-Spline Raycasting, Six-Direction Box-Spline Raycasting on FCC, Kim 2012 method

## Overview
An efficient and accurate isosurface rendering algorithm for natural $C^1$ splines on the face-centered cubic (FCC) lattice, leveraging fast evaluation of the spline field and its gradient, efficient empty-space skipping, and a novel indexing scheme for 3D texture storage [S1]. It sets itself apart from Cartesian lattice methods by offering better sampling efficiency for low-rate signals, and from BCC methods by using a symmetric indexing scheme that is more cache-friendly along the z-axis, resulting in performance 2.4x faster than BCC raycasters [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A ray origin and direction, and an FCC dataset $V$ stored in a four-channel (RGBA) 3D texture [S1][S2, unofficial].
- Output: Isosurface color and normal at the intersection point.

**Data Structures:**
- **FCC Dataset:** Stored as a four-channel 3D texture [S1]. The FCC lattice $\mathbb{Z}_{\text{fcc}}$ is decomposed into four Cartesian lattices scaled by 2: $\mathbb{Z}_{\text{fcc}} = (2\mathbb{Z}^3) \cup (2\mathbb{Z}^3 + \xi_{110}) \cup (2\mathbb{Z}^3 + \xi_{101}) \cup (2\mathbb{Z}^3 + \xi_{011})$, where $\xi_{110}=(1,1,0)^T$, $\xi_{101}=(1,0,1)^T$, $\xi_{011}=(0,1,1)^T$ [S1].
- **Transformation Arrays:** Pre-defined arrays `T[10]` and `R[10]` store translation vectors and rotation/reflection signs for tetrahedra indices 0–9 [S2, unofficial].
- **Stencil Array:** `stencil[19]` contains the relative offsets for the 19 data samples required for evaluation [S2, unofficial].

**Definitions:**
- **FCC Lattice:** $\mathbb{Z}_{\text{fcc}} := \{ j \in \mathbb{Z}^3 : j(1) + j(2) + j(3) \text{ is even} \}$ [S1].
- **Generator Matrix:** $G_{\text{fcc}} = \begin{bmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{bmatrix}$ [S1].
- **Direction Matrix:** $\Xi_{\text{fcc}} = \begin{bmatrix} 1 & -1 & 1 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 & 1 & -1 \\ 0 & 0 & 1 & -1 & 1 & 1 \end{bmatrix}$ [S1].
- **Center Shift:** $\xi_c = \frac{1}{2} \sum_{\xi \in \Xi_{\text{fcc}}} \xi = (1, 1, 1)^T$ [S1].
- **Box-Spline:** $M_{\text{fcc}}(\mathbf{x}) := |\det G_{\text{fcc}}| M_{\Xi_{\text{fcc}}}(\mathbf{x} + \xi_c)$, where $|\det G_{\text{fcc}}| = 2$ [S1].
- **Parity:** $\pi = ((1, 1, 1) \cdot \lfloor \mathbf{x} \rfloor) \& 1$ [S2, unofficial].

**Steps:**
1. **Cube Decomposition:** Decompose space into cubes $\{ \mathbf{j} + [0, 1)^3 : \mathbf{j} \in \mathbb{Z}^3 \}$ based on three axis-aligned knot planes [S1]. Split cubes into even parity ($\mathbf{j} \in \mathbb{Z}_{\text{fcc}}$) and odd parity ($\mathbf{j} \notin \mathbb{Z}_{\text{fcc}}$) groups [S1].
2. **Parity and Reflection:** Compute parity $\pi$ of the integer part of the ray point [S2, unofficial]. If $\pi = 1$, reflect the fractional part: $\tilde{\mathbf{x}} \leftarrow (1, 1, 1) - \tilde{\mathbf{x}}$ [S2, unofficial].
3. **Tetrahedron Indexing:** Determine the tetrahedron index $i \in \{0, \dots, 4\}$ by comparing dot products of the (possibly reflected) fractional part $\tilde{\mathbf{x}}$ with specific vectors [S2, unofficial]:
   - If $(-1, -1, -1) \cdot \tilde{\mathbf{x}} > -1$, then $i=0$ [S2, unofficial].
   - Else if $(1, 1, -1) \cdot \tilde{\mathbf{x}} > 1$, then $i=1$ [S2, unofficial].
   - Else if $(1, -1, 1) \cdot \tilde{\mathbf{x}} > 1$, then $i=2$ [S2, unofficial].
   - Else if $(-1, 1, 1) \cdot \tilde{\mathbf{x}} > 1$, then $i=3$ [S2, unofficial].
   - Else $i=4$ [S2, unofficial].
4. **Type Determination:** Determine the tetrahedron type $\tau$: if $i=4$ then $\tau=1$ (odd parity type), else $\tau=0$ (even parity type) [S2, unofficial].
5. **Index Adjustment:** If $\pi=1$, adjust the index: $i \leftarrow i+5$ [S2, unofficial].
6. **Transformation:** Compute the transformation matrix $R$ and offset vector $y$ (stored in `T[i]` and `R[i]`) for the selected tetrahedron index $i$ to map the local coordinate to the canonical form [S2, unofficial].
7. **Sample Fetching:** Fetch 19 data samples from the volume texture using axis-aligned fetching [S2, unofficial]. The origin is updated by `T[i]`, and the local position is transformed by `R[i]` before fetching the stencil points defined in `stencil[19]` [S2, unofficial].
8. **Spline Evaluation:** Evaluate the spline using the fetched samples and the transformed local coordinate [S1].
9. **Normal Computation:** Compute the normal using the property that a directional derivative is a backward difference of another box-spline, requiring three additional quadratic box-splines [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def fetch_texture(tex, coord):
    return tex[coord]

# Pre-defined constants from [S2, unofficial]
T = [
    (0,0,0), (1,1,0), (1,0,1), (0,1,1), (0,0,0),
    (1,1,1), (0,0,1), (0,1,0), (1,0,0), (1,1,1)
]
R = [
    (1,1,1), (-1,-1,1), (-1,1,-1), (1,-1,-1), (1,1,1),
    (-1,-1,-1), (1,1,-1), (1,-1,1), (-1,1,1), (-1,-1,-1)
]
stencil = [
    (0,0,0), (2,0,0), (0,2,0), (0,0,2), (2,1,1), (0,1,1),
    (0,1,-1), (0,-1,-1), (0,-1,1), (1,2,1), (1,0,1), (-1,0,1),
    (-1,0,-1), (1,0,-1), (1,1,2), (1,1,0), (-1,1,0), (-1,-1,0), (1,-1,0)
]

def evaluate_fcc(p_in, volume_tex):
    # 1. Floor and fractional part
    origin = tuple(math.floor(x) for x in p_in)
    p_cube = tuple(p_in[i] - origin[i] for i in range(3))
    
    # 2. Parity
    parity = sum(origin) & 1
    
    # 3. Reflect if odd parity
    if parity == 1:
        p_cube = tuple(1.0 - x for x in p_cube)
        
    # 4. Determine tetrahedron index i (0-4)
    if dot(p_cube, (-1, -1, -1)) > -1:
        itet = 0
    elif dot(p_cube, (1, 1, -1)) > 1:
        itet = 1
    elif dot(p_cube, (1, -1, 1)) > 1:
        itet = 2
    elif dot(p_cube, (-1, 1, 1)) > 1:
        itet = 3
    else:
        itet = 4
        
    # 5. Determine type
    type_val = 1 if itet == 4 else 0
    
    # 6. Adjust index for parity
    if parity == 1:
        itet += 5
        
    # 7. Transform local coordinate and origin
    current_origin = tuple(origin[j] + T[itet][j] for j in range(3))
    rot = R[itet]
    
    # 8. Fetch 19 samples
    samples = []
    for i in range(19):
        fcc = tuple(current_origin[j] + rot[j] * stencil[i][j] for j in range(3))
        samples.append(fetch_texture(volume_tex, fcc))
        
    return samples, type_val, parity
```

**Parameters:**
- **Polynomial Degree:** 3 (6 directions - 3 dimensions) [S1].
- **Approximation Order:** 2 [S1].
- **Quasi-interpolation Prefilter:** $q_{\text{fcc}}(j) = 36/24$ if $j=0$; $-1/24$ if $j \in \{\pm\xi : \xi \in \Xi_{\text{fcc}}\}$; 0 otherwise [S1].

**Edge Cases and Pitfalls:**
- Storing FCC datasets in GPU memory by splitting into four Cartesian lattices is not cache-friendly [S2, unofficial].
- Grouping into a four-channel 3D texture requires channel selection which slows down performance due to lack of native channel selection on current GPUs [S2, unofficial].

## Subtopics

### Quartic Box-Spline on BCC Lattice
A raycasting method using a 7-direction quartic box-spline on the Body-Centered Cubic (BCC) lattice [S2, unofficial]. It computes parity vector $\pi = \lfloor \mathbf{x} \rfloor \mod 2$, origin offset $o = \lfloor \mathbf{x} \rfloor + \pi$, and rotation vector $R_c = (1,1,1) - 2\pi$ [S2, unofficial]. The tetrahedron index is determined by component comparisons of the transformed local coordinate [S2, unofficial]. Compared to [Finkbeiner et al. 2010], it is 1.2x faster [S2, unofficial]. Compared to [Csébfalvi and Hadwiger 2006], it is 0.4x slower (i.e., slower) [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Interactive speed of 20–70 fps for isosurface generation [S1].
- **Pre-processing:** 20 to 30-fold improvement using OpenCL kernels for quasi-interpolation and min/max cell construction [S1].
- **Performance:** 2.4x faster than BCC method [Finkbeiner et al. 2010], but 0.4x slower (i.e., slower) than Cartesian lattice method [Sigg & Hadwiger 2005] [S2, unofficial].
- **Hardware:** Tested on Intel Core i7 860, NVIDIA GeForce GTX 460 [S2, unofficial].
- **Strengths:** Fast, accurate, and stable evaluation; efficient empty-space skipping; symmetric indexing scheme [S1].
- **Limitations:** Slower than Cartesian methods; channel selection overhead in texture fetching [S2, unofficial].
- **When to use:** When high-quality isosurfaces are needed for FCC datasets and performance is critical, especially compared to BCC methods [S1].
- **When not to use:** When maximum speed is required and Cartesian data is available [S2, unofficial].

## Background
Originated by Minho Kim in 2012 [S1]. The FCC lattice is optimal for datasets sampled at a low rate [S1]. The six-direction box-spline filter on the FCC lattice was first proposed by Entezari [5] and later investigated by Kim et al. [14] [S1]. The method leverages the isotropic structure of the FCC lattice [S1].

## Sources
[S1] GPU Isosurface Raycasting of FCC Datasets, https://minho-kim-uos.github.io/papers/kim12gpu.pdf, fetched 2026-10-29
[S2] GPU Isosurface Raycasting of Volume Datasets Based On Box-Splines, https://minho-kim-uos.github.io/papers/birs13.pdf, fetched 2026-10-29 (unofficial)
