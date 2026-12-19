# Budgeted-GS Factoring LOD

Also called: Budget-Centered Training (BCT) context, Factored LOD

## Overview
Budgeted-GS Factoring LOD is a hierarchical rendering method for 3D Gaussian Splatting that reduces computational load by replacing groups of primitives with equivalent "planks" based on a pixel-footprint budget [S1, unofficial]. It solves the problem of rendering millions of primitives in real-time by dynamically selecting between raw, fine, and coarse representations depending on the primitive's projected size relative to the pixel grid [S1, unofficial]. It differs from sibling methods like [Compositing Tree Rendering](5860-compositing-tree-rendering.md) and [Octree-based Entropy Rendering](13580-octree-based-entropy-rendering.md) by using a deterministic geometric threshold (the "floor law") to select the optimal budget, achieving a steeper error-compression curve than standard compression methods [S1, unofficial].

## How it works
The method consists of a construction phase (building the hierarchy) and a rendering phase (selecting tiers) [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- A set of $N$ 3D Gaussians defined by mean $\mu_i$, rotation $R_i$, scale $\sigma_i$, opacity $\alpha_i$, and spherical harmonic (SH) color coefficients [S1, unofficial].
- Camera parameters: position $p$, focal length $f$ (in pixels) [S1, unofficial].
- Budget parameter $c$ (scalar) [S1, unofficial].

**Outputs:**
- A rendered image where each pixel is computed using the appropriate tier of primitives (raw, fine, or coarse) [S1, unofficial].

### Data Structures
1.  **Primitive Plank:** A transformed representation of a Gaussian [S1, unofficial].
    -   Fields: $\mu$ (mean), $R$ (rotation matrix), $h$ (height, $3\sigma$), $\alpha$ (opacity) [S1, unofficial].
2.  **Equivalent Plank:** A single primitive representing a bucket of original planks [S1, unofficial].
    -   Fields: $c^*$ (centroid), $R^*$ (rotation), $h^*$ (height), $w^*$ (weight/opacity), and SH coefficients [S1, unofficial].
    -   Derived from eigendecomposition of the inertia tensor $T^*$ [S1, unofficial].
3.  **Octree:**
    -   Structure: GPU-based octree partitioning the scene bounding box [S1, unofficial].
    -   Leaf Capacity: 4096 primitives [S1, unofficial].
    -   Node Content: Each node (leaf or internal) stores a list of equivalent planks, one per scale band [S1, unofficial]. Raw primitives are retained in Morton order in the leaves for the finest tier [S1, unofficial].
4.  **Scale Bands:**
    -   Defined within each leaf [S1, unofficial].
    -   Index $\ell = \lfloor \log_2 (s/s_{base}) \rfloor$ [S1, unofficial].
    -   $s = \max(h)$ of planks in the leaf [S1, unofficial].
    -   $s_{base}$ is the 5% quantile of $s$ across the entire scene [S1, unofficial].

### Parameters
-   **Bucket Size:** Maximum 256 planks per bucket within a (leaf, band) group [S1, unofficial].
-   **Budget Parameter $c$:** Controls the tiering threshold [S1, unofficial].
    -   $c=1$: Exactly resolvable (reference tier) [S1, unofficial].
    -   $c>1$: Collapses sub-pixel content [S1, unofficial].
    -   $c<1$: Super-resolving regime [S1, unofficial].
    -   Typical value: $c \approx 0.3$ for distant aerial cameras [S1, unofficial].

### Construction Steps
1.  **Convert to Planks:** For each primitive $i$, compute height $h_i = 3\sigma_i$ [S1, unofficial].
2.  **Build Octree:** Partition the scene bounding box into an octree with leaf capacity 4096 [S1, unofficial].
3.  **Band Splitting:** For each leaf, calculate $s = \max(h)$ of its planks [S1, unofficial]. Determine $s_{base}$ as the 5% quantile of $s$ across the scene [S1, unofficial]. Assign each plank to band $\ell = \lfloor \log_2 (s/s_{base}) \rfloor$ [S1, unofficial].
4.  **Bucketing:** Within each (leaf, band) group:
    -   Order planks by Morton code [S1, unofficial].
    -   Split into consecutive buckets of size $\le 256$ [S1, unofficial].
5.  **Factoring (Moment Matching):** For each bucket, compute the equivalent plank $(c^*, R^*, h^*, w^*)$ by conserving weighted volume $W$, centroid $c^*$, and inertia tensor $T^*$ [S1, unofficial].
    -   Compute weighted volume:
        $$ W = \sum_{i \in \text{bucket}} \alpha_i |V_i| $$
    -   Compute centroid:
        $$ c^* = \frac{\sum_{i \in \text{bucket}} \alpha_i |V_i| \mu_i}{W} $$
    -   Compute Inertia Tensor $T^*$:
        $$ T^* = \sum_{i \in \text{bucket}} \alpha_i |V_i| \left( (\mu_i - c^*)(\mu_i - c^*)^\top + \frac{1}{3} R_i \text{diag}(h_i)^2 R_i^\top \right) $$
        Where $|V_i|$ is the volume associated with primitive $i$ (derived from scale) [S1, unofficial].
    -   Derive Equivalent Plank: Perform eigendecomposition on $T^*$ to get $R^*, h^*$ [S1, unofficial]. Compute weight $w^* = W/|V^*| \in [0,1]$ [S1, unofficial].
    -   Handle Colors: Compute opacity-weighted first moments of SH coefficients for the equivalent plank [S1, unofficial].
6.  **Aggregate Bottom-Up:** Apply steps 3-5 to internal nodes of the octree [S1, unofficial]. Each (node, band) stores one aggregate equivalent plank [S1, unofficial].

### Rendering Steps
1.  **Calculate Threshold:** For each (leaf, band) group, calculate the threshold $t$:
    $$ t = c \cdot \frac{d}{f} $$
    Where $d$ is the distance from camera position $p$ to the centroid of the group, and $f$ is the focal length in pixels [S1, unofficial].
2.  **Determine Mean Scale:** Calculate $\bar{s}$ (mean scale of raw planks in the group) and $\bar{h}$ (scale of the equivalent plank) [S1, unofficial].
3.  **Assign Tier:**
    -   **Raw Tier:** If $\bar{s} \ge t$. Render original Gaussians individually [S1, unofficial].
    -   **Fine Tier:** If $\bar{s} < t \le \bar{h}$ [S1, unofficial]. Render the fine equivalent planks (one per bucket) [S1, unofficial].
    -   **Coarse Tier:** If $\bar{h} < t$. Render the single aggregate plank of the (leaf, band) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def morton_code_3d(coords):
    """Standard 3D Morton code for spatial locality [G]."""
    x, y, z = coords
    m = 0
    for i in range(10):
        m |= ((x >> i) & 1) << (3 * i)
        m |= ((y >> i) & 1) << (3 * i + 1)
        m |= ((z >> i) & 1) << (3 * i + 2)
    return m

def gaussian_volume(sigma):
    """Ellipsoid volume from scale vector [G]."""
    return np.prod(sigma)

def factor_bucket(bucket):
    """Compute equivalent plank for a bucket of planks per [S1, unofficial]."""
    W = 0.0
    centroid_sum = np.zeros(3)
    
    # Pass 1: Compute W and c*
    for plank in bucket:
        vol = gaussian_volume(plank['sigma'])
        weight = plank['alpha'] * vol
        W += weight
        centroid_sum += weight * plank['mu']
        
    if W == 0:
        return None
        
    c_star = centroid_sum / W
    
    # Pass 2: Compute T*
    inertia_sum = np.zeros((3, 3))
    for plank in bucket:
        vol = gaussian_volume(plank['sigma'])
        weight = plank['alpha'] * vol
        mu = plank['mu']
        R = plank['R']
        h = plank['h']
        
        diff = mu - c_star
        term1 = np.outer(diff, diff)
        
        # h is a scalar or vector; diag(h)^2 handles both
        diag_h_sq = np.diag(np.full(3, h**2) if np.isscalar(h) else h**2)
        term2 = (1.0 / 3.0) * (R @ diag_h_sq @ R.T)
        
        inertia_sum += weight * (term1 + term2)
        
    # Eigendecomposition for R*, h*
    eigenvalues, eigenvectors = np.linalg.eigh(inertia_sum)
    R_star = eigenvectors
    
    # Derive h* from eigenvalues (standard mapping for equivalent plank)
    h_star = np.sqrt(np.abs(eigenvalues))
    
    # Compute w*
    vol_star = gaussian_volume(h_star)
    w_star = W / vol_star
    w_star = np.clip(w_star, 0.0, 1.0)
    
    # SH coefficients: opacity-weighted first moments [S1, unofficial]
    sh_star = np.zeros_like(bucket[0]['sh'])
    for plank in bucket:
        sh_star += plank['alpha'] * plank['sh']
    sh_star /= (W + 1e-8)
    
    return {
        'mu': c_star,
        'R': R_star,
        'h': h_star,
        'alpha': w_star,
        'sh': sh_star
    }

def construct_budgeted_gs(primitives, scene_bbox, c=1.0):
    """
    primitives: list of dicts with keys 'mu', 'R', 'sigma', 'alpha', 'sh'
    scene_bbox: bounding box of the scene
    c: budget parameter
    Returns: octree structure with bands and equivalent planks
    """
    # Step 1: Convert to Planks
    planks = []
    for p in primitives:
        h = 3.0 * np.max(p['sigma']) if np.ndim(p['sigma']) > 0 else 3.0 * p['sigma']
        planks.append({
            'mu': p['mu'],
            'R': p['R'],
            'sigma': p['sigma'],
            'h': h,
            'alpha': p['alpha'],
            'sh': p['sh'],
            'id': p.get('id', None)
        })

    # Step 2: Build Octree (Logical partitioning)
    # Group planks into leaf buckets of capacity 4096
    leaves = []
    for i in range(0, len(planks), 4096):
        leaves.append(planks[i:i+4096])
        
    # Step 3: Determine s_base (5% quantile of max h in leaves)
    leaf_max_hs = [max(p['h'] for p in leaf) if leaf else 0.0 for leaf in leaves]
    s_base = np.percentile(leaf_max_hs, 5) if leaf_max_hs else 1e-6

    # Step 4-5: Factorize Leaves
    for leaf in leaves:
        # Assign bands
        for plank in leaf:
            s = plank['h']
            plank['band'] = int(np.floor(np.log2(s / s_base))) if s_base > 0 else 0
        
        # Group by band
        bands = {}
        for plank in leaf:
            bands.setdefault(plank['band'], []).append(plank)
        
        leaf.bands = {}
        for band_idx, band_planks in bands.items():
            # Order by Morton code
            band_planks.sort(key=lambda x: morton_code_3d(x['mu']))
            
            # Split into buckets of 256
            buckets = [band_planks[j:j+256] for j in range(0, len(band_planks), 256)]
            
            equivalent_planks = [factor_bucket(buck) for buck in buckets]
            leaf.bands[band_idx] = equivalent_planks

    # Step 6: Aggregate Bottom-Up (Simplified for leaves; internal nodes follow same logic)
    # In practice, internal nodes collect child bands, recompute s, re-bucket, and factor.
    return leaves

def assign_tiers(leaves, camera, c=1.0):
    """
    camera: dict with 'p' (position), 'f' (focal length)
    Returns: list of tier assignments per (leaf, band)
    """
    p = np.array(camera['p'])
    f = camera['f']
    assignments = []
    
    for leaf in leaves:
        for band_idx, eq_planks in leaf.bands.items():
            raw_planks = leaf  # Raw planks are retained in Morton order
            if not raw_planks:
                continue
                
            # Calculate centroid and mean scale of raw planks in this band
            band_raw = [rp for rp in raw_planks if rp.get('band') == band_idx]
            if not band_raw:
                continue
                
            centroid = np.mean([rp['mu'] for rp in band_raw], axis=0)
            mean_s = np.mean([rp['h'] for rp in band_raw])
            
            d = np.linalg.norm(p - centroid)
            t = c * d / f
            
            # Determine equivalent plank scale
            h_bar = eq_planks[0]['h'] if eq_planks else 0.0
            
            if mean_s >= t:
                tier = 'raw'
            elif mean_s < t <= h_bar:
                tier = 'fine'
            else:
                tier = 'coarse'
                
            assignments.append({
                'leaf': id(leaf),
                'band': band_idx,
                'tier': tier,
                'centroid': centroid,
                'mean_s': mean_s,
                'h_bar': h_bar
            })
            
    return assignments
```

## Operating characteristics
-   **Time Complexity:** Construction is linear in the number of primitives, taking seconds on multi-million-primitive scenes on a single GPU [S1, unofficial]. Rendering is efficient as it reduces the number of primitives per pixel based on the budget [S1, unofficial].
-   **Memory Complexity:** The aggregate representation is 119× smaller than the input [S1, unofficial].
-   **Performance:** Achieves a steeper error-compression curve (slope approaching -0.5) compared to published compression methods (slopes [-0.28, +0.09]) [S1, unofficial].
-   **Strengths:** Real-time rendering of large-scale scenes; certified compression headroom; scalable to city scale [S1, unofficial].
-   **Limitations:** Requires pre-processing/construction; relies on the "floor law" assumption which may not hold for all scenes; super-resolving regime ($c<1$) may increase computational load [S1, unofficial].
-   **When to use:** Large-scale scenes with distant cameras (e.g., aerial views) where $c \approx 0.3$ is effective [S1, unofficial].
-   **When not to use:** Scenes requiring high-fidelity close-up views where raw tier is necessary, or scenes where the floor law does not provide a good approximation [S1, unofficial].

## Background
Budgeted-GS Factoring LOD was introduced in the paper "Budgeted-GS: Real-Time Large-Scale Gaussian Splatting via Factoring LOD" [S1, unofficial]. It builds on the principles of hierarchical rendering and moment matching [S1, unofficial]. The method leverages the "floor law" to determine the optimal budget for rendering, distinguishing it from traditional compression methods that operate in an over-budgeted regime [S1, unofficial].

## Sources
[S1] Budgeted-GS: Real-Time Large-Scale Gaussian Splatting via Factoring LOD, https://arxiv.org/abs/2610.03162, fetched 2026-10-29 (unofficial)
