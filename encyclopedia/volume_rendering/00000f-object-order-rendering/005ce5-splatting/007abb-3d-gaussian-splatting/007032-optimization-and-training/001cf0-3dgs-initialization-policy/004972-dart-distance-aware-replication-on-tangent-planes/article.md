# DART (Distance-Aware Replication on Tangent-planes)
## Overview
DART is a pre-processing initialization policy for 3D Gaussian Splatting that enriches a sparse Structure-from-Motion (SfM) point cloud by generating additional samples on local tangent planes [S1]. It solves the problem of sparse seeding in scene peripheries and low-texture regions, which typically leads to poor reconstruction quality in those areas [S1]. Unlike dynamic densification methods that spawn primitives during training based on view-space gradients, DART acts once before optimization using only the initial SfM geometry, making it independent of the backbone’s densification dynamics [S1]. Its distinguishing feature is distance-aware replication: the radius of the tangent disk grows with the point’s distance from the scene center, providing wider spread where the SfM cloud is naturally sparser [S1].

## How it works
**Inputs:**
- Initial SfM point cloud $P = \{p_i\}_{i=1}^N$, where each $p_i$ has a 3D position and color [S1].
- Multiplier $m$: total number of points generated per original SfM point (including the original) [S1].
- Radius bounds $\rho_{min}, \rho_{max}$: lower and upper bounds for the tangent disk radius, expressed as fractions of the robust scene radius $R$ [S1].
- $K_{nn}$: number of nearest neighbors for PCA normal estimation [S1].
- $T_w$: number of Weiszfeld iterations for center estimation [S1].

**Outputs:**
- Augmented point cloud $P_{aug}$ containing the original points and their generated replicas [S1].

**Data Structures:**
- Points are represented as tuples $(x, y, z, r, g, b)$ [G].
- Vectors are 3D Euclidean coordinates [G].

**Steps:**

1. **Compute Robust Scene Center:**
   Calculate the L1-median (geometric median) $c$ of the point cloud $P$ using the Weiszfeld iteration [S1]. Initialize $c^{(0)}$ as the arithmetic mean of $P$ [S1]. Iterate for $T_w$ steps:
   $$ c^{(k+1)} = \frac{\sum_{i=1}^N \frac{p_i}{\|p_i - c^{(k)}\|}}{\sum_{i=1}^N \frac{1}{\|p_i - c^{(k)}\|}} $$
   [S1]

2. **Compute Robust Scene Radius:**
   Calculate $R$ as the 95th-percentile distance from the center $c$ [S1]:
   $$ R = \text{Percentile}_{95}\left( \{ \|p_i - c\| : p_i \in P \} \right) $$
   [S1]

3. **Process Each Point:**
   For each point $p_i \in P$:
   
   a. **Distance Calculation:**
      Compute the Euclidean distance $d_i$ from the center and the normalized, clipped distance $\hat{d}_i$ [S1]:
      $$ d_i = \|p_i - c\| $$
      $$ \hat{d}_i = \text{clip}\left( \frac{d_i}{R}, 0, 1 \right) $$
      [S1]
      Normalizing by $R$ (the 95th-percentile radius) prevents distant outliers from collapsing the radius schedule toward $\rho_{min}$ [S1].

   b. **Tangent Plane Estimation:**
      Identify the $K_{nn}$ nearest neighbors $N_i$ of $p_i$ in 3D space using Euclidean distance [S1]. Compute the centroid $\bar{p}_i$ of $N_i$ and the sample covariance matrix $\text{Cov}(N_i)$ [S1]:
      $$ \bar{p}_i = \frac{1}{K_{nn}} \sum_{j \in N_i} p_j $$
      $$ \text{Cov}(N_i) = \frac{1}{K_{nn}} \sum_{j \in N_i} (p_j - \bar{p}_i)(p_j - \bar{p}_i)^\top $$
      [S1]
      The local normal $n_i$ is the unit eigenvector of $\text{Cov}(N_i)$ associated with the smallest eigenvalue [S1]:
      $$ n_i = \arg \min_{\|u\|_2=1} u^\top \text{Cov}(N_i) u $$
      [S1]
      Construct an orthonormal tangent basis $(e_i^{(1)}, e_i^{(2)})$ by choosing any unit vector $e_i^{(1)}$ perpendicular to $n_i$ and setting [S1]:
      $$ e_i^{(2)} = n_i \times e_i^{(1)} $$
      [S1]

   c. **Radius Assignment:**
      Assign the disk radius $\rho_i$ as a linear function of $\hat{d}_i$ [S1]:
      $$ \rho_i = R \cdot \left[ \rho_{min} + \hat{d}_i (\rho_{max} - \rho_{min}) \right] $$
      [S1]
      Points at the scene center receive radius $\rho_{min}R$; points at or beyond the 95th-percentile shell receive $\rho_{max}R$ [S1].

   d. **Disk Sampling:**
      Generate $m-1$ new samples. For each sample $k \in \{1, \dots, m-1\}$ [S1]:
      i. Draw two independent uniform random variables $\xi_1, \xi_2 \sim \text{Uniform}[0, 1]$ [S1].
      ii. Compute polar coordinates [S1]:
          $$ r = \rho_i \xi_1 $$
          $$ \theta = 2\pi \xi_2 $$
          [S1]
      iii. Compute the new sample position $q$ [S1]:
          $$ q = p_i + r \cos(\theta) e_i^{(1)} + r \sin(\theta) e_i^{(2)} $$
          [S1]
      iv. Assign the color of $p_i$ to $q$ [S1].
      v. Add $q$ to $P_{aug}$ [S1].

   e. Add the original $p_i$ to $P_{aug}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def norm(v):
    return math.sqrt(sum(x * x for x in v))

def normalize(v):
    n = norm(v)
    if n < 1e-8:
        return v
    return tuple(x / n for x in v)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def scale_matrix(M, s):
    return [[M[i][j] * s for j in range(3)] for i in range(3)]

def eig_3x3_symmetric(M):
    # Pure Python Jacobi iteration for 3x3 symmetric eigendecomposition
    V = [[1,0,0],[0,1,0],[0,0,1]]
    M = [row[:] for row in M] # copy
    for _ in range(100):
        max_val = 0.0
        p, q = 0, 1
        for i in range(3):
            for j in range(i+1, 3):
                if abs(M[i][j]) > max_val:
                    max_val = abs(M[i][j])
                    p, q = i, j
        if max_val < 1e-10:
            break
        theta = 0.5 * math.atan2(2*M[p][q], M[q][q] - M[p][p])
        c, s = math.cos(theta), math.sin(theta)
        for i in range(3):
            if i != p and i != q:
                M[i][p], M[i][q] = c*M[i][p] + s*M[i][q], -s*M[i][p] + c*M[i][q]
                M[p][i], M[q][i] = M[i][p], M[i][q]
        M[p][p], M[q][q] = c**2*M[p][p] + s**2*M[q][q] + 2*s*c*M[p][q], s**2*M[p][p] + c**2*M[q][q] - 2*s*c*M[p][q]
        M[p][q] = M[q][p] = 0.0
        for i in range(3):
            V[i][p], V[i][q] = c*V[i][p] + s*V[i][q], -s*V[i][p] + c*V[i][q]
    eigenvalues = [M[i][i] for i in range(3)]
    eigenvectors = [[V[i][j] for i in range(3)] for j in range(3)]
    return eigenvalues, eigenvectors

def get_knn(points, target_pos, k):
    # Brute-force KNN search
    dists = [(norm([p.pos[i] - target_pos[i] for i in range(3)]), p) for p in points]
    dists.sort(key=lambda x: x[0])
    return [p for _, p in dists[:k]]

class Point:
    def __init__(self, pos, color):
        self.pos = pos
        self.color = color

def DART(P, m, rho_min, rho_max, Knn, Tw):
    # Stage 1: Robust Center and Radius
    c = tuple(sum(p.pos[i] for p in P) / len(P) for i in range(3))
    
    for _ in range(Tw):
        numerator = [0.0, 0.0, 0.0]
        denominator = 0.0
        for p in P:
            dist = norm([p.pos[i] - c[i] for i in range(3)])
            if dist < 1e-8:
                dist = 1e-8
            inv_dist = 1.0 / dist
            for i in range(3):
                numerator[i] += p.pos[i] * inv_dist
            denominator += inv_dist
        c = tuple(numerator[i] / denominator for i in range(3))

    distances = sorted([norm([p.pos[i] - c[i] for i in range(3)]) for p in P])
    R = distances[int(0.95 * len(distances))]

    Paug = []
    
    for p in P:
        # Stage 2: Tangent Plane Estimation
        neighbors = get_knn(P, p.pos, min(Knn, len(P)))
        centroid = tuple(sum(n.pos[i] for n in neighbors) / len(neighbors) for i in range(3))
        
        cov = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for n in neighbors:
            diff = [n.pos[i] - centroid[i] for i in range(3)]
            for i in range(3):
                for j in range(3):
                    cov[i][j] += diff[i] * diff[j]
        cov = scale_matrix(cov, 1.0 / len(neighbors))
        
        eigenvalues, eigenvectors = eig_3x3_symmetric(cov)
        min_idx = min(range(len(eigenvalues)), key=lambda i: eigenvalues[i])
        n_i = tuple(eigenvectors[min_idx][i] for i in range(3))
        n_i = normalize(n_i)
        
        # Construct tangent basis
        if abs(n_i[0]) < 0.9:
            e1 = normalize(cross(n_i, (1.0, 0.0, 0.0)))
        else:
            e1 = normalize(cross(n_i, (0.0, 1.0, 0.0)))
        e2 = cross(n_i, e1)
        
        # Stage 3: Radius Assignment
        d_i = norm([p.pos[i] - c[i] for i in range(3)])
        d_hat = min(max(d_i / R, 0.0), 1.0)
        rho_i = R * (rho_min + d_hat * (rho_max - rho_min))
        
        Paug.append(Point(pos=p.pos, color=p.color))
        
        # Stage 4: Disk Sampling
        for _ in range(m - 1):
            xi1 = random.uniform(0, 1)
            xi2 = random.uniform(0, 1)
            r = rho_i * xi1
            theta = 2 * math.pi * xi2
            q_pos = tuple(p.pos[i] + r * math.cos(theta) * e1[i] + r * math.sin(theta) * e2[i] for i in range(3))
            Paug.append(Point(pos=q_pos, color=p.color))
            
    return Paug
```

**Parameters:**
- $m$: Multiplier for the number of additional samples. Total points per original point becomes $m$ [S1].
- $\rho_{min}$: Lower bound for disk radius, relative to $R$ [S1].
- $\rho_{max}$: Upper bound for disk radius, relative to $R$ [S1].
- $K_{nn}$: Number of nearest neighbors for PCA [S1].
- $T_w$: Number of Weiszfeld iterations [S1].

**Edge Cases and Pitfalls:**
- **Coincident Center:** If a point $p_i$ coincides with the current Weiszfeld estimate $c$, the distance is zero, causing division by zero in the iteration. A small epsilon guard is required [G].
- **Degenerate Neighbors:** If $K_{nn}$ neighbors are collinear or coplanar, the covariance matrix may be singular or ill-conditioned. The smallest eigenvalue eigenvector is still well-defined for planar data, but numerical stability should be monitored [G].
- **Outliers:** Using the 95th-percentile radius $R$ instead of the maximum distance prevents a single distant outlier from collapsing the radius schedule toward $\rho_{min}$ [S1].

## Subtopics

### [Semi-Dense Point Cloud Initialization](14626-semi-dense-point-cloud-initialization.md)
A method for generating the initial set of primitives for 3D Gaussian Splatting by leveraging dense feature correspondences rather than traditional sparse detector-based matches. It addresses the trade-off between training time and rendering quality, specifically improving performance on textureless surfaces and unbounded backgrounds where sparse initialization often fails. Unlike sparse methods, it provides a denser seeding that supports fixed-budget training pipelines when combined with scale-invariant density parameterization.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Independent of the backbone’s densification dynamics; acts once before optimization; distance-aware radius allocation improves coverage in sparse peripheries [S1].
- **Limitations:** Does not spawn primitives during training in response to view-space gradients, acting only once before optimization [S1].
- **When to use:** When the initial SfM cloud is sparse in the periphery or low-texture regions [S1].

## Background
DART was introduced in the paper "DART-3DGS: Distance-Aware Replication and Age-Gated Densification for 3D Gaussian Splatting" [S1]. It is designed to work with vanilla 3D Gaussian Splatting as the primary backbone, and can also be applied to anchor-based methods like Scaffold-GS [S1]. The method addresses the limitations of sparse seeding in periphery and low-texture regions by enriching the initial cloud with distance-aware tangent plane samples [S1].

## Sources
[S1] DART-3DGS: Distance-Aware Replication and Age-Gated Densification for 3D Gaussian Splatting, https://europepmc.org/article/PMC/PMC13705904, fetched 2026-10-27
