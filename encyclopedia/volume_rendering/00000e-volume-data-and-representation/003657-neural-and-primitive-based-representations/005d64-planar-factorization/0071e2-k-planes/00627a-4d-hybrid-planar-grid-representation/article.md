# 4D Hybrid Planar-Grid Representation
Also called: 4D Hybrid Planar-Grid

## Overview
The 4D Hybrid Planar-Grid Representation is a neural field method for large-scale dynamic scene reconstruction that combines coarse-resolution multi-planar features with high-resolution hash grids to balance efficiency and accuracy [S1]. It addresses the scalability limits of dense 3D grids and the visual artifacts of pure hash grids by decomposing the 4D space into static and dynamic components [S1]. It leverages the smoothness of planar factorization for global structure and the precision of hash mapping for fine details [S1]. It builds on [K-planes](3317-k-planes.md) by extending planar factorization to 4D and incorporating hash grids [S1]. It distinguishes itself from [TriPlane NeRF](6932-triplane-nerf.md) by explicitly separating temporal dynamics into dedicated dynamic planes and hash structures for large-scale driving scenarios [S1].

## How it works
**Inputs and Outputs:**
* **Input:** 4D coordinates $(x, y, z, t)$ representing spatial position and time [S1].
* **Output:** Feature vectors $\mathbf{f}_\mathrm{planar}$ and $\mathbf{f}_\mathrm{hash}$ used to predict scene properties (e.g., density, color, LiDAR intensity) [S1].

**Data Structures:**
1. **Planar Feature Grid ($\mathbf{V}$):**
   * Layout: Stores features for 6 orthogonal planes: static $(xy, xz, yz)$ and dynamic $(xt, yt, zt)$ [S1].
   * Dimensions: Spatial resolution $M$ for static planes; spatial resolution $M$ and temporal resolution $H$ for dynamic planes [S1].
   * Size: $\mathbf{V} \in \mathbb{R}^{(3 M^{2} + 3 M H) C}$, where $C$ is the number of channels [S1].
   * Interpolation: Bilinear interpolation [S1].
2. **Hash Feature Grid ($\mathbf{G}$):**
   * Layout: Stores features for static 3D space $(xyz)$ and dynamic 3D subspaces $(xyt, xzt, yzt)$ [S1].
   * Dimensions: Static component uses resolution $M$; dynamic components use resolution $M$ (spatial) and $H$ (temporal) [S1].
   * Size: $\mathbf{G} \in \mathbb{R}^{(M^{3} + 3 M^{2} H) C}$ [S1].
   * Compression: The dense grid is compressed via hash mapping to reduce parameters [S1].
   * Interpolation: Trilinear interpolation [S1].

**Numbered Steps:**
1. **Project to Planar Features:** Project 4D coordinates $(x, y, z, t)$ into the 6 orthogonal planes: $xy, xz, yz$ (static) and $xt, yt, zt$ (dynamic) [S1]. Retrieve features from $\mathbf{V}$ using bilinear interpolation [S1]. Compute static planar features by combining $xy, xz, yz$ features [S1]. Compute dynamic planar features by combining $xt, yt, zt$ features [S1]. Apply Hadamard product ($\odot$) to multiply static features together and dynamic features together [S1]. Concatenate multiscale features in a coarse-to-fine manner [S1].
2. **Project to Hash Features:** Project 4D coordinates into static 3D hash grid ($xyz$) and dynamic 3D hash grids ($xyt, xzt, yzt$) [S1]. Retrieve features from $\mathbf{G}$ using trilinear interpolation [S1]. Compute static hash feature from the $xyz$ grid [S1]. Compute dynamic hash feature from the $xyt, xzt, yzt$ grids [S1]. Apply Hadamard product to multiply dynamic hash features [S1].
3. **Combine Features:** Concatenate the planar and hash feature vectors into a final representation [G].

**Formulas:**
The planar feature is defined as [S1]:
$$
\mathbf {f}_\mathrm {planar} = {\mathcal S}\left (\mathbf {V}, \left (x,y,z,t\right )\right ), \quad \mathbf {V} \in \mathbb {R}^{(3 M^{2} + 3 M H) C}
$$
where $\mathcal{S}$ projects coordinates into planes and interpolates bilinearly [S1].

The hash feature is defined as [S1]:
$$
\mathbf {f}_\mathrm {hash} = {\mathcal S}\left (\mathbf {G}, \left (x, y, z, t\right )\right ), \quad \mathbf {G} \in \mathbb {R}^{(M^{3} + 3 M^{2} H) C}
$$
where $\mathcal{S}$ projects coordinates into hash grids and interpolates trilinearly [S1].

**Parameters:**
* $M$: Spatial resolution for planar features and base hash grid resolution [S1].
* $H$: Temporal resolution for dynamic planar features and dynamic hash grids [S1].
* $C$: Number of feature channels [S1].
* Typical values: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
* **Hash Collisions:** Pure hash grids suffer from collisions, but the sparsity of LiDAR point clouds in large-scale scenes substantially avoids adverse effects [S1].
* **Visual Artifacts:** Pure hash grid representation suffers from visual artifacts and noisy reconstruction results, impeding accurate object geometry construction [S1].
* **Scalability:** Dense 3D grids (e.g., TiNeuVox) are unscalable for large-scale scenarios due to cubic complexity growth [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_4d_hybrid_features(x, y, z, t, V, G, M, H, C):
    """
    Retrieves hybrid planar-hash features for a 4D coordinate.
    
    Args:
        x, y, z, t: Float coordinates in normalized space.
        V: Planar feature grid tensor of shape (3*M^2 + 3*M*H, C).
           Layout: [xy, xz, yz, xt, yt, zt] planes.
        G: Hash feature grid (accessed via hash map).
           Layout: Static xyz grid and dynamic xyt, xzt, yzt grids.
        M: Spatial resolution.
        H: Temporal resolution.
        C: Channel dimension.
        
    Returns:
        f_planar, f_hash: Feature vectors for planar and hash components.
    """
    # 1. Planar Features
    # Static planes: xy, xz, yz
    f_xy = bilinear_interpolate(V[0], x, y)
    f_xz = bilinear_interpolate(V[1], x, z)
    f_yz = bilinear_interpolate(V[2], y, z)
    f_planar_static = f_xy * f_xz * f_yz  # Hadamard product

    # Dynamic planes: xt, yt, zt
    f_xt = bilinear_interpolate(V[3], x, t)
    f_yt = bilinear_interpolate(V[4], y, t)
    f_zt = bilinear_interpolate(V[5], z, t)
    f_planar_dynamic = f_xt * f_yt * f_zt  # Hadamard product

    # Concatenate multiscale features in a coarse-to-fine manner [G]
    f_planar = concatenate(f_planar_static, f_planar_dynamic)

    # 2. Hash Features
    # Static 3D grid: xyz
    f_hash_static = trilinear_interpolate(G.static_xyz, x, y, z)

    # Dynamic 3D grids: xyt, xzt, yzt
    f_hash_xt = trilinear_interpolate(G.dynamic_xyt, x, y, t)
    f_hash_xz = trilinear_interpolate(G.dynamic_xzt, x, z, t)
    f_hash_yz = trilinear_interpolate(G.dynamic_yzt, y, z, t)
    f_hash_dynamic = f_hash_xt * f_hash_xz * f_hash_yz  # Hadamard product

    # Concatenate hash features [G]
    f_hash = concatenate(f_hash_static, f_hash_dynamic)

    # 3. Combine planar and hash features [G]
    f = concatenate(f_planar, f_hash)

    return f_planar, f_hash

def bilinear_interpolate(grid, u, v):
    # Standard bilinear interpolation [G]
    u0, u1 = int(u), int(u) + 1
    v0, v1 = int(v), int(v) + 1
    w00 = grid[u0, v0]
    w01 = grid[u0, v1]
    w10 = grid[u1, v0]
    w11 = grid[u1, v1]
    return (w00 * (1 - u) * (1 - v) + w01 * (1 - u) * v + 
            w10 * u * (1 - v) + w11 * u * v)

def trilinear_interpolate(grid, u, v, w):
    # Standard trilinear interpolation [G]
    u0, u1 = int(u), int(u) + 1
    v0, v1 = int(v), int(v) + 1
    w0, w1 = int(w), int(w) + 1
    c000 = grid[u0, v0, w0]
    c001 = grid[u0, v0, w1]
    c010 = grid[u0, v1, w0]
    c011 = grid[u0, v1, w1]
    c100 = grid[u1, v0, w0]
    c101 = grid[u1, v0, w1]
    c110 = grid[u1, v1, w0]
    c111 = grid[u1, v1, w1]
    return (c000*(1-u)*(1-v)*(1-w) + c001*(1-u)*(1-v)*w + 
            c010*(1-u)*v*(1-w) + c011*(1-u)*v*w + 
            c100*u*(1-v)*(1-w) + c101*u*(1-v)*w + 
            c110*u*v*(1-w) + c111*u*v*w)

def concatenate(a, b):
    # Standard feature concatenation [G]
    return a + b  # Placeholder for actual tensor concat operation
```

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1].
* **Memory Complexity:** The planar component scales with $O(M^2 + MH)$ per channel, and the hash component scales with $O(M^3 + M^2H)$ per channel, but the hash grid is compressed, reducing effective memory usage compared to dense grids [S1].
* **Measured Performance:** Not given in the sources [S1].
* **Strengths:** Efficient and effective reconstruction for large-scale dynamic driving scenarios; high accuracy and efficiency by combining smooth planar features with detailed hash grids; reduces parameter quantities compared to dense 3D grids [S1].
* **Limitations:** Pure hash grids alone suffer from artifacts; requires careful balancing of planar and hash resolutions [S1].
* **When to Use:** Large-scale dynamic scenes, particularly LiDAR point cloud reconstruction, where both global smoothness and fine detail are required [S1].
* **When Not to Use:** Not given in the sources [S1].

## Background
The 4D Hybrid Planar-Grid Representation was introduced in the paper "LiDAR4D: Dynamic Neural Fields for Novel Space-Time View LiDAR Synthesis" [S1]. It was developed to address the limitations of existing neural fields for large-scale dynamic driving scenarios, specifically the unscalability of dense 3D grids and the artifacts of pure hash grids [S1]. The method builds on the planar factorization concept from K-planes [S1] and incorporates hash grids from Instant-NGP [S1] to achieve a hybrid representation. It is used for novel space-time view LiDAR synthesis, modeling geometric depth, reflection intensity, and ray-drop probability of LiDAR point clouds [S1].

## Sources
[S1] LiDAR4D: Dynamic Neural Fields for Novel Space-Time View LiDAR Synthesis, https://doi.org/10.1109/cvpr52733.2024.00492, fetched 2026-10-30
