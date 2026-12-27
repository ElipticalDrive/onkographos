# Simplex Noise 4D Evaluation

Also called: 4D Simplex Noise Evaluation, Perlin Simplex 4D, Simplex Noise 4D, Simplex-noise.js 4D implementation, SimplexNoise.Evaluate 4D

## Overview
This method computes the scalar noise value at a 4D point $(x, y, z, w)$ by evaluating the contributions of the five vertices of the simplex cell containing the point [S2, unofficial]. It extends the 3D algorithm by handling the higher-dimensional simplex geometry and gradient space [S2, unofficial]. It differs from standard Perlin noise by using a skewed grid of simplices to reduce directional artifacts, and from OpenSimplex by using a fixed set of 32 gradients rather than a specialized 4D gradient set optimized for specific lattice structures [S2, S3, unofficial].

## How it works

### Inputs and Outputs
- **Inputs**: Four floating-point coordinates $x, y, z, w$.
- **Outputs**: A single floating-point noise value, typically normalized to $[-1, 1]$.

### Data Structures
The method relies on precomputed lookup tables generated once at initialization [S2, unofficial].
1. **Permutation Table (`perm`)**:
    - Size: 512 entries.
    - Type: Unsigned 8-bit integer (`uint8`).
    - Layout: A shuffled permutation of integers $0 \dots 255$, repeated twice. This allows masking with `& 255` to handle coordinate overflow without modulo operations [S2, unofficial].
    - Generation: Fisher-Yates shuffle of $0 \dots 255$, concatenated with itself [S2, unofficial].
2. **Gradient Lookup Tables (`permGrad4x`, `permGrad4y`, `permGrad4z`, `permGrad4w`)**:
    - Size: 512 entries each.
    - Type: 64-bit float (`float64` or `double`).
    - Layout: Precomputed values to avoid repeated indexing and modulo during evaluation [S2, unofficial].
    - Derivation:
      $$ \text{permGrad4x}[v] = \text{grad4}[(v \pmod{32}) \times 4 + 0] $$
      $$ \text{permGrad4y}[v] = \text{grad4}[(v \pmod{32}) \times 4 + 1] $$
      $$ \text{permGrad4z}[v] = \text{grad4}[(v \pmod{32}) \times 4 + 2] $$
      $$ \text{permGrad4w}[v] = \text{grad4}[(v \pmod{32}) \times 4 + 3] $$
    - Where `grad4` is an array of 32 4D gradient vectors [S2, unofficial].
3. **Simplex Corner Lookup Table (`simplex`)** (Alternative Method):
    - Some implementations use a lookup table `simplex[256]` where each entry is a 4-element array of integers [S1, unofficial]. This table maps the corner ordering index $c$ to the offsets $(i_1, j_1, k_1, l_1)$, $(i_2, j_2, k_2, l_2)$, and $(i_3, j_3, k_3, l_3)$ for the intermediate vertices [S1, unofficial].

### Constants
- **F4**: Skew factor for 4D space, $(\sqrt{5}-1)/4$ [G].
- **G4**: Unskew factor for 4D space, $(5-\sqrt{5})/20$ [G].
- **NORM_4D**: Normalization constant. Source [S2, unofficial] uses $32.0$, while Source [S1, unofficial] uses $27.0$ [S1, S2, unofficial].

### Numbered Steps

1. **Skew Input Space**:
    Calculate the skew factor offset $s$ and integer grid coordinates $(i, j, k, l)$:
    $$ s = (x + y + z + w) \times F4 $$
    $$ i = \lfloor x + s \rfloor $$
    $$ j = \lfloor y + s \rfloor $$
    $$ k = \lfloor z + s \rfloor $$
    $$ l = \lfloor w + s \rfloor $$
    Here, $\lfloor \cdot \rfloor$ denotes the floor function (truncation towards negative infinity) [S2, unofficial].

2. **Unskew Cell Origin**:
    Calculate the unskew offset $t$ and the unskewed origin $(X_0, Y_0, Z_0, W_0)$ of the simplex cell:
    $$ t = (i + j + k + l) \times G4 $$
    $$ X_0 = i - t $$
    $$ Y_0 = j - t $$
    $$ Z_0 = k - t $$
    $$ W_0 = l - t $$

3. **Compute Relative Coordinates**:
    Calculate the coordinates of the input point relative to the cell origin:
    $$ x_0 = x - X_0 $$
    $$ y_0 = y - Y_0 $$
    $$ z_0 = z - Z_0 $$
    $$ w_0 = w - W_0 $$

4. **Determine Simplex Corner Offsets**:
    Determine the order of the simplex vertices by comparing the relative coordinates [S1, unofficial]. This defines the offsets for the three intermediate vertices (corners 1, 2, 3) relative to the origin (corner 0) [S2, unofficial].
    
    *Method A (Ranking, from [S2, unofficial]):*
    Initialize rank counters: `rankx=0, ranky=0, rankz=0, rankw=0` [S2, unofficial].
    Perform 6 comparisons:
    - If $x_0 > y_0$, `rankx++`; else `ranky++` [S2, unofficial].
    - If $x_0 > z_0$, `rankx++`; else `rankz++` [S2, unofficial].
    - If $x_0 > w_0$, `rankx++`; else `rankw++` [S2, unofficial].
    - If $y_0 > z_0$, `ranky++`; else `rankz++` [S2, unofficial].
    - If $y_0 > w_0$, `ranky++`; else `rankw++` [S2, unofficial].
    - If $z_0 > w_0$, `rankz++`; else `rankw++` [S2, unofficial].
    
    The offsets for the corners are determined by the ranks:
    - Corner 1 (first intermediate): $(i_1, j_1, k_1, l_1)$ where $i_1 = 1$ if `rankx` $\ge 3$ else $0$, etc. [S2, unofficial].
    - Corner 2 (second intermediate): $(i_2, j_2, k_2, l_2)$ where $i_2 = 1$ if `rankx` $\ge 2$ else $0$, etc. [S2, unofficial].
    - Corner 3 (third intermediate): $(i_3, j_3, k_3, l_3)$ where $i_3 = 1$ if `rankx` $\ge 1$ else $0$, etc. [S2, unofficial].
    - Corner 4 (final vertex): Offsets are always $(1, 1, 1, 1)$ [S2, unofficial].

    *Method B (Lookup Table, from [S1, unofficial]):*
    Compute an index $c$ by comparing relative coordinates:
    $$ c = 0 $$
    If $x_0 > y_0$, $c += 32$.
    If $x_0 > z_0$, $c += 16$.
    If $y_0 > z_0$, $c += 8$.
    If $x_0 > w_0$, $c += 4$.
    If $y_0 > w_0$, $c += 2$.
    If $z_0 > w_0$, $c += 1$.
    Look up offsets from `simplex[c]` [S1, unofficial].

5. **Calculate Vertex Coordinates in Unskewed Space**:
    Compute the relative coordinates for all 5 vertices of the simplex (0 to 4) [S2, unofficial]:
    -   Vertex 0: $(x_0, y_0, z_0, w_0)$
    -   Vertex 1: $(x_1, y_1, z_1, w_1) = (x_0 - i_1 + G4, y_0 - j_1 + G4, z_0 - k_1 + G4, w_0 - l_1 + G4)$ [S2, unofficial]
    -   Vertex 2: $(x_2, y_2, z_2, w_2) = (x_0 - i_2 + 2G4, y_0 - j_2 + 2G4, z_0 - k_2 + 2G4, w_0 - l_2 + 2G4)$ [S2, unofficial]
    -   Vertex 3: $(x_3, y_3, z_3, w_3) = (x_0 - i_3 + 3G4, y_0 - j_3 + 3G4, z_0 - k_3 + 3G4, w_0 - l_3 + 3G4)$ [S2, unofficial]
    -   Vertex 4: $(x_4, y_4, z_4, w_4) = (x_0 - 1 + 4G4, y_0 - 1 + 4G4, z_0 - 1 + 4G4, w_0 - 1 + 4G4)$ [S2, unofficial]

6. **Hash Gradient Indices**:
    Compute the hashed gradient indices for each vertex using the permutation table [S2, unofficial]. Mask the integer coordinates to wrap around the 256-entry permutation table [S2, unofficial].
    $$ ii = i \ \& \ 255 $$
    $$ jj = j \ \& \ 255 $$
    $$ kk = k \ \& \ 255 $$
    $$ ll = l \ \& \ 255 $$
    
    $$ gi_0 = \text{perm}[ii + \text{perm}[jj + \text{perm}[kk + \text{perm}[ll]]]] \pmod{32} $$
    $$ gi_1 = \text{perm}[ii + i_1 + \text{perm}[jj + j_1 + \text{perm}[kk + k_1 + \text{perm}[ll + l_1]]]] \pmod{32} $$
    $$ gi_2 = \text{perm}[ii + i_2 + \text{perm}[jj + j_2 + \text{perm}[kk + k_2 + \text{perm}[ll + l_2]]]] \pmod{32} $$
    $$ gi_3 = \text{perm}[ii + i_3 + \text{perm}[jj + j_3 + \text{perm}[kk + k_3 + \text{perm}[ll + l_3]]]] \pmod{32} $$
    $$ gi_4 = \text{perm}[ii + 1 + \text{perm}[jj + 1 + \text{perm}[kk + 1 + \text{perm}[ll + 1]]]] \pmod{32} $$

7. **Compute Contributions**:
    For each vertex $v \in \{0, 1, 2, 3, 4\}$, calculate the contribution $n_v$:
    $$ t_v = 0.6 - x_v^2 - y_v^2 - z_v^2 - w_v^2 $$
    If $t_v < 0$, then $n_v = 0.0$.
    Otherwise:
    $$ t_v = t_v \times t_v $$
    $$ n_v = t_v \times t_v \times ( \text{permGrad4x}[gi_v] x_v + \text{permGrad4y}[gi_v] y_v + \text{permGrad4z}[gi_v] z_v + \text{permGrad4w}[gi_v] w_v ) $$

8. **Sum and Scale**:
    $$ \text{result} = 32.0 \times (n_0 + n_1 + n_2 + n_3 + n_4) $$
    Return `result`.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def simplex_noise_4d(x, y, z, w, perm, perm_grad_x, perm_grad_y, perm_grad_z, perm_grad_w):
    # Constants
    F4 = (math.sqrt(5.0) - 1.0) / 4.0  # [G]
    G4 = (5.0 - math.sqrt(5.0)) / 20.0 # [G]
    
    # Step 1: Skew input space
    s = (x + y + z + w) * F4
    i = math.floor(x + s)
    j = math.floor(y + s)
    k = math.floor(z + s)
    l = math.floor(w + s)
    
    # Step 2: Unskew cell origin
    t = (i + j + k + l) * G4
    X0 = i - t
    Y0 = j - t
    Z0 = k - t
    W0 = l - t
    
    # Step 3: Relative coordinates
    x0 = x - X0
    y0 = y - Y0
    z0 = z - Z0
    w0 = w - W0
    
    # Step 4: Determine corner offsets by ranking
    rank_x = 0
    rank_y = 0
    rank_z = 0
    rank_w = 0
    
    if x0 > y0: rank_x += 1
    else: rank_y += 1
    
    if x0 > z0: rank_x += 1
    else: rank_z += 1
    
    if x0 > w0: rank_x += 1
    else: rank_w += 1
    
    if y0 > z0: rank_y += 1
    else: rank_z += 1
    
    if y0 > w0: rank_y += 1
    else: rank_w += 1
    
    if z0 > w0: rank_z += 1
    else: rank_w += 1
    
    i1 = 1 if rank_x >= 3 else 0
    j1 = 1 if rank_y >= 3 else 0
    k1 = 1 if rank_z >= 3 else 0
    l1 = 1 if rank_w >= 3 else 0
    
    i2 = 1 if rank_x >= 2 else 0
    j2 = 1 if rank_y >= 2 else 0
    k2 = 1 if rank_z >= 2 else 0
    l2 = 1 if rank_w >= 2 else 0
    
    i3 = 1 if rank_x >= 1 else 0
    j3 = 1 if rank_y >= 1 else 0
    k3 = 1 if rank_z >= 1 else 0
    l3 = 1 if rank_w >= 1 else 0
    
    # Step 5: Vertex coordinates
    x1 = x0 - i1 + G4
    y1 = y0 - j1 + G4
    z1 = z0 - k1 + G4
    w1 = w0 - l1 + G4
    
    x2 = x0 - i2 + 2.0 * G4
    y2 = y0 - j2 + 2.0 * G4
    z2 = z0 - k2 + 2.0 * G4
    w2 = w0 - l2 + 2.0 * G4
    
    x3 = x0 - i3 + 3.0 * G4
    y3 = y0 - j3 + 3.0 * G4
    z3 = z0 - k3 + 3.0 * G4
    w3 = w0 - l3 + 3.0 * G4
    
    x4 = x0 - 1.0 + 4.0 * G4
    y4 = y0 - 1.0 + 4.0 * G4
    z4 = z0 - 1.0 + 4.0 * G4
    w4 = w0 - 1.0 + 4.0 * G4
    
    # Step 6: Hash gradient indices
    ii = int(i) & 255
    jj = int(j) & 255
    kk = int(k) & 255
    ll = int(l) & 255
    
    gi0 = perm[ii + perm[jj + perm[kk + perm[ll]]]] % 32
    gi1 = perm[ii + i1 + perm[jj + j1 + perm[kk + k1 + perm[ll + l1]]]] % 32
    gi2 = perm[ii + i2 + perm[jj + j2 + perm[kk + k2 + perm[ll + l2]]]] % 32
    gi3 = perm[ii + i3 + perm[jj + j3 + perm[kk + k3 + perm[ll + l3]]]] % 32
    gi4 = perm[ii + 1 + perm[jj + 1 + perm[kk + 1 + perm[ll + 1]]]] % 32
    
    # Step 7: Contributions
    n0 = 0.0
    t0 = 0.6 - x0*x0 - y0*y0 - z0*z0 - w0*w0
    if t0 >= 0:
        t0 *= t0
        n0 = t0 * t0 * (perm_grad_x[gi0]*x0 + perm_grad_y[gi0]*y0 + perm_grad_z[gi0]*z0 + perm_grad_w[gi0]*w0)
        
    n1 = 0.0
    t1 = 0.6 - x1*x1 - y1*y1 - z1*z1 - w1*w1
    if t1 >= 0:
        t1 *= t1
        n1 = t1 * t1 * (perm_grad_x[gi1]*x1 + perm_grad_y[gi1]*y1 + perm_grad_z[gi1]*z1 + perm_grad_w[gi1]*w1)
        
    n2 = 0.0
    t2 = 0.6 - x2*x2 - y2*y2 - z2*z2 - w2*w2
    if t2 >= 0:
        t2 *= t2
        n2 = t2 * t2 * (perm_grad_x[gi2]*x2 + perm_grad_y[gi2]*y2 + perm_grad_z[gi2]*z2 + perm_grad_w[gi2]*w2)
        
    n3 = 0.0
    t3 = 0.6 - x3*x3 - y3*y3 - z3*z3 - w3*w3
    if t3 >= 0:
        t3 *= t3
        n3 = t3 * t3 * (perm_grad_x[gi3]*x3 + perm_grad_y[gi3]*y3 + perm_grad_z[gi3]*z3 + perm_grad_w[gi3]*w3)
        
    n4 = 0.0
    t4 = 0.6 - x4*x4 - y4*y4 - z4*z4 - w4*w4
    if t4 >= 0:
        t4 *= t4
        n4 = t4 * t4 * (perm_grad_x[gi4]*x4 + perm_grad_y[gi4]*y4 + perm_grad_z[gi4]*z4 + perm_grad_w[gi4]*w4)
        
    # Step 8: Sum and scale
    return 32.0 * (n0 + n1 + n2 + n3 + n4)
```

### Parameters
- **F4**: Skew factor. Value is $(\sqrt{5}-1)/4$ [G].
- **G4**: Unskew factor. Value is $(5-\sqrt{5})/20$ [G].
- **Normalization**: $32.0$ [S2, unofficial].

### Edge Cases and Pitfalls
- **Contribution Cutoff**: If the squared distance from a vertex to the point exceeds $0.6$ (i.e., $t_v < 0$), the contribution is zero. This ensures only the 5 closest corners contribute [S2, unofficial].
- **Large Coordinates**: Input coordinates larger than $2^{31}$ may cause integer overflow in the hashing step if the implementation uses 32-bit integers for the permutation table indices. The coordinates should be finite and within the range $(-2^{31}, 2^{31})$ [S2, unofficial].

## Operating characteristics

### Time and Memory Complexity
- **Time**: $O(1)$ per evaluation. The number of operations is constant (fixed number of comparisons, arithmetic operations, and table lookups) [S2, unofficial].
- **Memory**: $O(1)$ auxiliary memory for the evaluation itself, plus $O(1)$ for the precomputed tables (512 `uint8` for perm, 4x512 `float64` for gradients) [S2, unofficial].

### Measured Performance
- On a Ryzen 5950X: 2D Noise achieves 72,916,215 ops/sec, 3D Noise achieves 47,855,199 ops/sec, and 4D Noise achieves 35,564,111 ops/sec [S2, unofficial].

### Strengths and Limitations
- **Strengths**: Reduced directional artifacts compared to Perlin noise due to the simplex grid structure [S2, unofficial]. Efficient evaluation using precomputed tables to avoid repeated modulo and indexing operations [S2, unofficial].
- **Limitations**: 4D evaluation is significantly slower than 2D or 3D due to the increased number of vertices (5 vs 3 or 4) and comparisons [S2, unofficial]. Requires precomputed permutation and gradient tables [S2, unofficial].

### When to Use
- Use when 4D procedural noise is required. Do not use if input coordinates exceed $2^{31}$ without handling integer overflow in hashing [S2, unofficial].

## Background

### Origin
Simplex noise was introduced by Ken Perlin as an improvement over his earlier Perlin noise [S2, unofficial]. The 4D extension follows the same principles, generalizing the simplex geometry to 4 dimensions [S2, unofficial]. The specific implementation details provided here are based on the `simplex-noise.js` library [S2, unofficial] and the OpenSimplex variant [S3, unofficial].

### History
Not given in the sources.

### Usage
Not given in the sources.

## Sources

[S1] DanielAkesson/Marching-Cubes, https://github.com/DanielAkesson/Marching-Cubes, fetched 2026-10-31 (unofficial)
[S2] Simplex-noise.js: A fast simplex noise implementation in JavaScript, https://github.com/jwagner/simplex-noise.js, fetched 2026-11-02 (unofficial)
[S3] Supprocom/OpenSimplexNoise, https://github.com/Supprocom/OpenSimplexNoise, fetched 2026-11-06 (unofficial)
