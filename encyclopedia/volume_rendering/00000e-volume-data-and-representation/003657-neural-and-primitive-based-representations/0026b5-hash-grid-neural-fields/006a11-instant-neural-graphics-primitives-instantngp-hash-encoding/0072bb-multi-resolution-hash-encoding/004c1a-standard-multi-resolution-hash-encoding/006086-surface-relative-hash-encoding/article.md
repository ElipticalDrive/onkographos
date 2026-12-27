# Surface-Relative Hash Encoding

Also called: Surface-Relative Representation

## Overview
Surface-Relative Hash Encoding is a representation method that maps 3D points to feature vectors by conditioning on a human body surface point cloud, enabling high-fidelity novel view synthesis [S1, unofficial]. It differs from standard hash encodings by incorporating geometric priors from a template surface via k-nearest neighbor (KNN) aggregation, which resolves artifacts around body joints (e.g., armpits) common in single-neighbor approaches and reduces computational cost compared to exact surface distance queries [S1, unofficial]. It builds on [Standard Multi-resolution Hash Encoding](13152-standard-multi-resolution-hash-encoding.md) [G].

## How it works
**Inputs:**
- Query point $\mathbf{x}$ in posed space at frame $t$ [S1, unofficial].
- Current human surface point cloud/mesh $T_t$ (e.g., SMPL or SelfRecon mesh) [S1, unofficial].
- Template surface $T_0$ (canonical frame) [S1, unofficial].

**Outputs:**
- Blended feature vector $\text{Rel}(\mathbf{x}|T_t)$ used to compute color and density [S1, unofficial].

**Data Structures:**
- Surface point clouds $T_t, T_0$: Sets of 3D vertices with associated normal vectors [S1, unofficial].
- Hash encoder $H$: Multi-resolution hash tables mapping coordinates to feature vectors [G].

**Steps:**
1. **KNN Search:** Find the $k$-nearest points $N_k(\mathbf{x}) = \{r_1, r_2, \dots, r_k\}$ in the current surface $T_t$ using the KNN algorithm [S1, unofficial].
2. **Correspondence Mapping:** For each neighbor, retrieve its corresponding point in the template surface $T_0$ [S1, unofficial].
3. **Relative Representation Construction:** Construct the relative representation for each neighbor using the template coordinate and signed distance [S1, unofficial].
4. **Normalization:** Normalize each relative representation to obtain $\hat{r}_i$ [G].
5. **Hash Encoding:** Encode each $\hat{r}_i$ using the multi-resolution hash encoder $h(\cdot|H)$ to get feature vectors $h(\hat{r}_i|H)$ [S1, unofficial]. This follows the standard multi-resolution hash encoding principles: scaling coordinates by $2^l$, computing voxel indices, hashing 8 neighbors, retrieving features, and trilinear interpolation per level $l \in \{0, \dots, L-1\}$, then concatenating [G].
6. **Weight Calculation:** Compute blending weights based on the angle between the query point and the surface normal [S1, unofficial].
7. **Feature Blending:** Aggregate the encoded features using the computed weights via a weighted average [S1, unofficial].

**Formulas:**
- Neighbor set: $N_k(\mathbf{x}) = \{r_1, r_2, \dots, r_k\}$, where $r_i = (\bar{\mathbf{p}}_i, d_i(\mathbf{x}))$ [S1, unofficial]. Here $\mathbf{p}_i \in T_t$ is the coordinate of the $i$-th nearest point, $\bar{\mathbf{p}}_i$ is its corresponding point in $T_0$, and $d_i(\mathbf{x})$ is the signed distance from $\mathbf{p}_i$ to $\mathbf{x}$ [S1, unofficial].
- Blending weights: $w_i = |\cos(\mathbf{x} - \mathbf{p}_i, \mathbf{n}_i)|$, where $\mathbf{n}_i$ is the normal vector of $\mathbf{p}_i$ on $T_t$ [S1, unofficial].
- Blended feature vector: $\text{Rel}(\mathbf{x}|T_t) = \frac{\sum_{i=1}^k w_i h(\hat{r}_i|H)}{\sum_{i=1}^k w_i}$ [S1, unofficial].

**Parameters:**
- $k$: number of nearest neighbors [S1, unofficial].
- Typical values for $L$, $T$, and $D$: Not given in the sources [S1, unofficial].

**Pitfalls:**
- Using only the single nearest point (as in HNeRF) leads to artifacts around body joints for unseen poses and incurs high computational cost for exact nearest point calculation on the face [S1, unofficial].
- The method assumes $T_t$ is available and accurately represents the human surface for the current frame [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def normalize(v):
    mag = math.sqrt(sum(x * x for x in v))
    return [x / mag for x in v]

def knn_search(query_point, surface_points, k):
    """Find k nearest vertices and their normals in surface_points [G]."""
    distances = [math.dist(query_point, p) for p in surface_points]
    indices = sorted(range(len(distances)), key=lambda i: distances[i])[:k]
    return [(surface_points[i], surface_points[i].normal) for i in indices]

def signed_distance(vertex, query_point):
    """Compute signed distance from vertex to query_point [G]."""
    return math.dist(vertex, query_point)

def multi_resolution_hash_encode(coord, hash_tables, num_levels, table_size):
    """Multi-resolution hash encoding following parent principles [G]."""
    x, y, z = coord
    concatenated_features = []
    for l in range(num_levels):
        scale = 2 ** l
        x_scaled = x * scale
        y_scaled = y * scale
        z_scaled = z * scale

        v_x = math.floor(x_scaled)
        v_y = math.floor(y_scaled)
        v_z = math.floor(z_scaled)

        u_x = x_scaled - v_x
        u_y = y_scaled - v_y
        u_z = z_scaled - v_z

        table = hash_tables[l]
        neighbors = []
        for dx in [0, 1]:
            for dy in [0, 1]:
                for dz in [0, 1]:
                    nx = v_x + dx
                    ny = v_y + dy
                    nz = v_z + dz
                    h = (nx ^ (ny << 16) ^ (nz << 32)) & 0xFFFFFFFF
                    idx = h % table_size
                    neighbors.append(table[idx])

        w000 = (1 - u_x) * (1 - u_y) * (1 - u_z)
        w100 = u_x * (1 - u_y) * (1 - u_z)
        w010 = (1 - u_x) * u_y * (1 - u_z)
        w110 = u_x * u_y * (1 - u_z)
        w001 = (1 - u_x) * (1 - u_y) * u_z
        w101 = u_x * (1 - u_y) * u_z
        w011 = (1 - u_x) * u_y * u_z
        w111 = u_x * u_y * u_z
        weights = [w000, w100, w010, w110, w001, w101, w011, w111]

        dim = len(neighbors[0])
        result = [0.0] * dim
        for i, w in enumerate(weights):
            for j in range(dim):
                result[j] += w * neighbors[i][j]
        concatenated_features.extend(result)
    return concatenated_features

def surface_relative_hash_encoding(x, T_t, T_0, H, k, num_levels, table_size):
    neighbors = knn_search(x, T_t, k)
    features = []
    weights = []

    for p_i, n_i in neighbors:
        p_bar_i = T_0.corresponding_point(p_i)
        d_i = signed_distance(p_i, x)
        r_i = (p_bar_i, d_i)
        r_hat_i = normalize(r_i)

        f_i = multi_resolution_hash_encode(r_hat_i, H, num_levels, table_size)
        w_i = abs(dot(normalize(x - p_i), n_i))

        features.append(f_i)
        weights.append(w_i)

    numerator = [0.0] * len(features[0])
    denominator = 0.0
    for w, f in zip(weights, features):
        denominator += w
        for j in range(len(numerator)):
            numerator[j] += w * f[j]

    return [val / denominator for val in numerator]
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Fast convergence, high-fidelity rendering, reduced artifacts at joints compared to single-neighbor methods, lower computational cost than exact surface distance queries [S1, unofficial].
- **Limitations:** Requires dense multi-view inputs or accurate surface reconstruction (SMPL/SelfRecon) for $T_t$; suitable primarily for static scenes [S1, unofficial].
- **When to use:** Human novel view synthesis where joint artifacts are a concern [S1, unofficial].
- **When not to use:** Static scenes without human subjects, or scenes where surface reconstruction is unreliable [S1, unofficial].

## Background
Originated in SelfNeRF, a method for fast training NeRF for humans [S1, unofficial]. It was introduced to address the limitations of static scene NeRFs and the artifacts of single-neighbor hash encodings in dynamic human scenarios [S1, unofficial]. The method leverages the consistency of human surface topology across poses by mapping points to a canonical template surface [S1, unofficial]. The source explicitly notes the method is "only suitable for static scenes and needs dense multi-view inputs" [S1, unofficial].

## Sources
[S1] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
