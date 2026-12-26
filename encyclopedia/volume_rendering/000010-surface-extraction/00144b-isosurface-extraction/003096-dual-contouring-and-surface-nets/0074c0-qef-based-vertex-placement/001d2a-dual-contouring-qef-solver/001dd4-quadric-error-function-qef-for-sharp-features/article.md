# Quadric Error Function (QEF) for Sharp Features

Also called: QEF for Sharp Features, QEF Solver, Quadric Error Function Solver, QEF Solver using SVD

## Overview
This method relocates vertices in Dual Contouring to preserve sharp features (edges and corners) by minimizing a combined Quadratic Error Function (QEF) derived from intersection planes and supporting planes [S1, unofficial]. It sets itself apart from standard QEF solvers by explicitly constructing supporting planes to stabilize the minimization process, thereby avoiding the numerical instabilities inherent in standard Quadric Error Metric (QEM) approaches [S1, unofficial]. It builds on [Dual Contouring QEF Solver](1424-dual-contouring-qef-solver.md) by providing the specific geometric construction required for sharp feature adaptation [G].

## How it works
**Inputs:** A set of $N$ intersection point-normal pairs $\{(p_i, n_i)\}$ for $i=0 \dots N-1$, where $p_i$ is the position where the isosurface intersects the voxel cell and $n_i$ is the surface normal at that point [S1, unofficial].
**Outputs:** The optimal vertex position $v$ that minimizes the combined error function [S1, unofficial].

### Data Structures
The method accumulates constraints into a symmetric data structure [S2, unofficial]. Based on [S2, unofficial], the `QefData` layout consists of:
*   `ata_00`, `ata_01`, `ata_02`, `ata_11`, `ata_12`, `ata_22`: Elements of the symmetric $3 \times 3$ matrix $A^T A$ (stored in upper triangular form) [S2, unofficial].
*   `atb_x`, `atb_y`, `atb_z`: Elements of the vector $A^T b$ [S2, unofficial].
*   `btb`: Scalar value representing the accumulated squared dot products [S2, unofficial].
*   `massPoint_x`, `massPoint_y`, `massPoint_z`: The accumulated sum of intersection points (used to compute the centroid) [S1, unofficial].
*   `numPoints`: Integer count of intersection points $N$ [S2, unofficial].

### Step 1: Compute Mass Point and Tangent Quadric
First, compute the mass point $p_{mass}$ and its associated normal $n_{mass}$ as the average of all intersection points and their normals [S1, unofficial].

$$ p_{mass} = \frac{1}{N} \sum_{i=0}^{N-1} p_i $$

Construct the tangent quadric $Q_I$ for each intersection point [S1, unofficial]. For a plane defined by $n_i^T v + d_i = 0$, the fundamental quadric form is $Q(v) = v^T A v + 2b^T v + c$, where $A = n_i n_i^T$, $b = d_i n_i$, and $c = d_i^2$ [S1, unofficial]. Here, $d_i = -n_i^T p_i$.

Alternatively, accumulate the QEF components directly [S2, unofficial]. For each point $p_i$ and normal $n_i$:
1.  Normalize $n_i$.
2.  Compute dot product $d_i = n_i \cdot p_i$ [S2, unofficial].
3.  Accumulate the outer product $n_i n_i^T$ into the symmetric matrix $A_{total}$ [S2, unofficial].
4.  Accumulate $d_i n_i$ into the vector $b_{total}$ [S2, unofficial].
5.  Accumulate $d_i^2$ into the scalar $c_{total}$ [S2, unofficial].

### Step 2: Construct Supporting Planes
To stabilize the solution, construct supporting planes $Q_S$ [S1, unofficial]. For each intersection point $p_i$:

1.  Compute the edge vector $e$:
    $$ e = \frac{p_{mass} - p_i}{\|p_{mass} - p_i\|} $$
    *Pitfall:* If $p_{mass} = p_i$, $e$ is zero [S1, unofficial]. This case must be handled as a degenerate input [G].

2.  Compute the intermediate normal $n_e$:
    $$ n_e = \frac{n_{mass} + n_i}{\|n_{mass} + n_i\|} $$
    *Pitfall:* If $n_{mass} = -n_i$, $n_e$ is zero [S1, unofficial]. This indicates parallel/opposite normals, resulting in a zero cross product later [S1, unofficial].

3.  Compute the supporting plane normal $n_s$:
    $$ n_s = \frac{n_e \times e}{\|n_e \times e\|} $$

4.  The supporting plane passes through $p_{mass}$ with normal $n_s$ [S1, unofficial]. The plane equation is $n_s^T (v - p_{mass}) = 0$, or $n_s^T v - n_s^T p_{mass} = 0$ [S1, unofficial].
    Let $d_s = -n_s^T p_{mass}$.
    Construct the quadric for this supporting plane: $A_s = n_s n_s^T$, $b_s = d_s n_s$, $c_s = d_s^2$ [S1, unofficial].

### Step 3: Combine Quadrics
Combine the tangent quadric $Q_I$ and the supporting quadric $Q_S$ into a final combined quadric $Q$ [S1, unofficial]:

$$ Q = Q_I + \alpha Q_S $$

The scaling factor $\alpha$ controls feature sharpness [S1, unofficial]. A typical value is $\alpha = 0.5$ [S1, unofficial]. Small values produce sharper features but may introduce instability [S1, unofficial].

### Step 4: Solve the QEF
Minimize $E(v) = v^T A_{final} v - 2 b_{final}^T v + c_{final}$, where $A_{final}, b_{final}, c_{final}$ are the sums of the components from $Q_I$ and $\alpha Q_S$ [S2, unofficial].

The minimizer is found by solving the linear system:
$$ A_{final} v = b_{final} $$

Since $A_{final}$ may be rank-deficient or ill-conditioned (especially for edges where $N < 3$), use Singular Value Decomposition (SVD) [S2, unofficial][S3, unofficial]. The implementation shifts the system to the mass point $p_{mass}$ to improve numerical conditioning, solving $A_{final} x = b_{final} - A_{final} p_{mass}$, then recovering $v = x + p_{mass}$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_qef_sharp_features(intersection_points, intersection_normals):
    """
    intersection_points: list of Vec3 (p_i)
    intersection_normals: list of Vec3 (n_i)
    Returns: Vec3 optimal vertex position
    """
    N = len(intersection_points)
    if N == 0:
        raise ValueError("No intersection points provided")

    # 1. Compute Mass Point
    mass_point = Vec3(0, 0, 0)
    for p in intersection_points:
        mass_point += p
    mass_point /= N

    # 2. Compute Mass Normal (average of normals)
    mass_normal = Vec3(0, 0, 0)
    for n in intersection_normals:
        mass_normal += n
    mass_normal = normalize(mass_normal)

    # Initialize accumulated matrices/vectors for Q_I and Q_S
    A_mat = SymmetricMatrix3() # zeros
    b_vec = Vec3(0, 0, 0)
    c_scalar = 0.0

    alpha = 0.5 # Sharpness factor

    for i in range(N):
        p_i = intersection_points[i]
        n_i = intersection_normals[i]
        
        # --- Tangent Plane Q_I ---
        d_i = dot(n_i, p_i)
        A_mat.add_outer_product(n_i)
        b_vec += n_i * d_i
        c_scalar += d_i * d_i

        # --- Supporting Plane Q_S ---
        diff = mass_point - p_i
        dist_sq = length_sq(diff)
        
        if dist_sq < 1e-9:
            continue 
            
        e = diff / math.sqrt(dist_sq)
        
        n_e = mass_normal + n_i
        n_e_norm_sq = length_sq(n_e)
        
        if n_e_norm_sq < 1e-9:
            continue 
            
        n_e = n_e / math.sqrt(n_e_norm_sq)
        
        n_s = cross(n_e, e)
        n_s_norm_sq = length_sq(n_s)
        
        if n_s_norm_sq < 1e-9:
            continue 
            
        n_s = n_s / math.sqrt(n_s_norm_sq)
        
        d_s = -dot(n_s, mass_point)
        
        A_mat.add_scaled_outer_product(n_s, alpha)
        b_vec += alpha * n_s * d_s
        c_scalar += alpha * d_s * d_s

    # 3. Solve A_mat * v = b_vec using SVD with mass point shift
    tmpv = mat_vec_mul_symmetric(A_mat, mass_point)
    b_shifted = b_vec - tmpv
    
    svd_tol = 1e-6
    pinv_tol = 1e-6
    x = svd_solve_symmetric(A_mat, b_shifted, svd_tol, pinv_tol)
    
    v = x + mass_point
    return v

# --- Helper Definitions ---

class Vec3:
    def __init__(self, x=0, y=0, z=0): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s): return Vec3(self.x / s, self.y / s, self.z / s)
    def __iadd__(self, other): self.x += other.x; self.y += other.y; self.z += other.z; return self
    def __imul__(self, s): self.x *= s; self.y *= s; self.z *= s; return self

def dot(a, b): return a.x*b.x + a.y*b.y + a.z*b.z
def cross(a, b): return Vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)
def length_sq(v): return v.x**2 + v.y**2 + v.z**2
def normalize(v): return v / math.sqrt(length_sq(v))

class SymmetricMatrix3:
    def __init__(self): self.m00, self.m01, self.m02, self.m11, self.m12, self.m22 = 0,0,0,0,0,0
    def add_outer_product(self, v):
        self.m00 += v.x*v.x; self.m01 += v.x*v.y; self.m02 += v.x*v.z
        self.m11 += v.y*v.y; self.m12 += v.y*v.z; self.m22 += v.z*v.z
    def add_scaled_outer_product(self, v, s):
        self.m00 += s*v.x*v.x; self.m01 += s*v.x*v.y; self.m02 += s*v.x*v.z
        self.m11 += s*v.y*v.y; self.m12 += s*v.y*v.z; self.m22 += s*v.z*v.z

def mat_vec_mul_symmetric(M, v):
    return Vec3(M.m00*v.x + M.m01*v.y + M.m02*v.z,
                M.m01*v.x + M.m11*v.y + M.m12*v.z,
                M.m02*v.x + M.m12*v.y + M.m22*v.z)

def svd_solve_symmetric(M, b, tol, pinv_tol):
    # Diagonalize symmetric M using Givens rotations [S2, unofficial]
    D = [[M.m00, M.m01, M.m02],
         [M.m01, M.m11, M.m12],
         [M.m02, M.m12, M.m22]]
    V = [[1,0,0],[0,1,0],[0,0,1]]
    
    for _ in range(10): # svd_sweeps
        max_val, p, q = 0, 0, 1
        if abs(D[0][1]) > max_val: max_val, p, q = abs(D[0][1]), 0, 1
        if abs(D[0][2]) > max_val: max_val, p, q = abs(D[0][2]), 0, 2
        if abs(D[1][2]) > max_val: max_val, p, q = abs(D[1][2]), 1, 2
        if max_val < tol: break
        
        theta = 0.25 * math.pi if abs(D[p][p] - D[q][q]) < 1e-12 else 0.5 * math.atan2(2 * D[p][q], D[p][p] - D[q][q])
        c, s = math.cos(theta), math.sin(theta)
        
        D_new = [row[:] for row in D]
        for i in range(3):
            if i != p and i != q:
                D_new[i][p] = c * D[i][p] + s * D[i][q]
                D_new[i][q] = -s * D[i][p] + c * D[i][q]
                D_new[p][i] = D_new[i][p]
                D_new[q][i] = D_new[i][q]
        D_new[p][p] = c*c*D[p][p] + 2*c*s*D[p][q] + s*s*D[q][q]
        D_new[q][q] = s*s*D[p][p] - 2*c*s*D[p][q] + c*c*D[q][q]
        D_new[p][q] = D_new[q][p] = 0.0
        D = D_new
        
        for i in range(3):
            v_p, v_q = V[i][p], V[i][q]
            V[i][p] = c * v_p + s * v_q
            V[i][q] = -s * v_p + c * v_q
            
    # Solve D V^T x = b => x = V D^+ V^T b
    Vt_b = [dot(V[i], b) for i in range(3)]
    x_vals = [Vt_b[i] / D[i][i] if abs(D[i][i]) > pinv_tol else 0.0 for i in range(3)]
    
    res = Vec3(0, 0, 0)
    for i in range(3):
        res += Vec3(V[i][0], V[i][1], V[i][2]) * x_vals[i]
    return res
```

**SVD Solver Details:**
The SVD algorithm uses Givens rotations to diagonalize the symmetric matrix $A$ [S2, unofficial].
1.  Decompose $A = U D U^T$.
2.  Compute $y = U^T rhs$.
3.  Compute $z_i = y_i / \sigma_i$ if $\sigma_i > \text{pinv\_tol}$, else $0$ [S2, unofficial].
4.  Compute $v = U z$.

Parameters:
*   `svd_tol`: Tolerance for SVD convergence [S2, unofficial].
*   `pinv_tol`: Tolerance for pseudoinverse computation; singular values below this are treated as zero [S2, unofficial].
*   `svd_sweeps`: Number of Givens rotation sweeps [S2, unofficial].

## Subtopics

### [QEF Boundary Constrained Vertex Placement](1740-qef-boundary-constrained-vertex-placement.md)
A fallback strategy for vertex placement when the optimal QEF solution lies outside the current voxel cell. It constrains the search space hierarchically (interior $\to$ faces $\to$ edges $\to$ corners) to ensure the vertex remains within cell boundaries.

### [Dual Contouring Configuration](21545-dual-contouring-configuration.md)
Applies volume and algorithm settings, such as voxel grid dimensions and sharp feature detection thresholds, to the compute shader kernels.

## Operating characteristics
**Time Complexity:** $O(N)$ to accumulate the quadric components, where $N$ is the number of intersection points per cell (typically $N \le 12$ for a cube) [S3, unofficial]. The SVD solve is $O(1)$ for a fixed $3 \times 3$ matrix [G].
**Memory Complexity:** $O(1)$ per cell, storing the accumulated symmetric matrix, vector, and scalar [G].
**Strengths:** Computationally efficient compared to general QEF solvers using QR decomposition or iterative methods [S1, unofficial]. The addition of supporting planes stabilizes the minimization, producing accurate sharp features without the instabilities of standard QEM [S1, unofficial].
**Limitations:** Relies on the quality of the intersection normals [G]. Degenerate cases (coincident points, parallel normals) require explicit handling to avoid division by zero or invalid planes [S1, unofficial]. The choice of $\alpha$ affects stability; too small a value may lead to instability, while too large a value may blur sharp features [S1, unofficial].

## Background
The Quadric Error Metric (QEM) was introduced by Garland and Heckbert [GH97] for mesh simplification [S1, unofficial]. In the context of Dual Contouring, it was adapted for vertex relocation to preserve sharp features [S1, unofficial]. The specific use of supporting planes to stabilize the QEF for sharp features in Dual Contouring is described in [S1, unofficial].

## Sources
[S1] Generating Smooth High-Quality Isosurfaces for Interactive Modeling and Visualization of Complex Terrains, https://doi.org/10.2312/pe/vmv/vmv12/079-086, fetched 2026-10-26 (unofficial)
[S2] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S3] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
