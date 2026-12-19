# Constrained Smoothing for Level-Set Extraction

Also called: Lempitsky CVPR10 smoothing

## Overview
Constrained smoothing for level-set extraction is a method to smooth the 0.5 level-set of binary volumes to improve mesh quality while preserving fine details, implemented via constrained optimization of a discrete Laplacian energy [S1, unofficial]. It differs from Gaussian smoothing by solving a constrained optimization problem that enforces hard bounds on the signed distance function, thereby preventing the erosion of thin structures and preserving the topological connectivity of the isosurface [S1, unofficial].

## How it works
**Inputs:**
- `binary_arr`: A 2D or 3D boolean array representing the binary embedding.
- `band_radius`: Radius of the band around the level-set for optimization variables. Default: 4 [S1, unofficial].
- `max_iters`: Maximum number of Jacobi iterations. Default: 500 [S1, unofficial].
- `rel_tol`: Relative tolerance for stopping criterion. Default: $10^{-6}$ [S1, unofficial].

**Outputs:**
- `distance`: A smoothed signed distance function array of the same shape as `binary_arr`.

**Data Structures:**
- `band`: Indices of cells where `abs(distance) <= band_radius` [S1, unofficial].
- `filterq`: An intermediate sparse matrix of size $(3N \times N)$ for 3D (or $2N \times N$ for 2D), where $N$ is the number of band cells [S1, unofficial]. It encodes the discrete Laplacian neighbor relations [G].
- `x`: Optimization variables, initialized to the distance values for the band cells [S1, unofficial].
- `lower_bound`, `upper_bound`: Hard constraints for the optimization variables [S1, unofficial].

**Steps:**

1. **Compute Signed Distance Function (EDT):**
   Compute the Euclidean distance transform of the binary array [S1, unofficial]. Let $D[v]$ be the distance to the nearest boundary [G].
   $$
   \text{distance}[v] = \begin{cases} 
   D[v] - 0.5 & \text{if } \text{binary\_arr}[v] \text{ is True} \\
   -D[\neg v] + 0.5 & \text{if } \text{binary\_arr}[v] \text{ is False}
   \end{cases}
   $$
   [S1, unofficial]

2. **Define Band:**
   Identify the band indices `band` where `abs(distance) <= band_radius` [S1, unofficial].

3. **Build Filter Matrix (`filterq`):**
   Construct the sparse matrix `filterq` representing the discrete Laplacian on the band variables [S1, unofficial].
   - Let $N$ be the number of band variables [G].
   - Initialize a sparse matrix `filterq` of size $(3N \times N)$ for 3D (or $2N \times N$ for 2D) [S1, unofficial].
   - Pad the band coordinate grid with $-1$ to simplify out-of-bounds checks [G].
   - For each band index $c$ at spatial coordinates $(i,j,k)$:
     - Set diagonal `filterq[3c, c] = -2`. Check neighbors $(i\pm1, j, k)$. If neighbor exists in band, set `filterq[3c, neighbor_idx] = 1` [S1, unofficial]. If neighbor is out-of-bounds or not in band, increment `filterq[3c, c]` by 1 [S1, unofficial].
     - Set diagonal `filterq[3c+1, c] = -2`. Check neighbors $(i, j\pm1, k)$. Apply same logic [S1, unofficial].
     - Set diagonal `filterq[3c+2, c] = -2`. Check neighbors $(i, j, k\pm1)$. Apply same logic [S1, unofficial].
   - Compute the operator $L = \text{filterq}^T \text{filterq}$ [S1, unofficial].

4. **Initialize Variables:**
   Set optimization variables $x$ to the distance values for the band cells: $x = \text{distance}[\text{band}]$ [S1, unofficial].

5. **Set Hard Constraints:**
   - `upper_bound`: For each element in $x$, if $x < 0$, `upper_bound` = $x$, else `upper_bound` = $\infty$. Clamp `upper_bound` to 0 if `abs(upper_bound) < 1` [S1, unofficial].
   - `lower_bound`: For each element in $x$, if $x > 0$, `lower_bound` = $x$, else `lower_bound` = $-\infty$. Clamp `lower_bound` to 0 if `abs(lower_bound) < 1` [S1, unofficial].

6. **Solve Constrained Minimization:**
   Minimize energy $E = \frac{1}{2} x^T L x$ using Jacobi iteration with relaxation weight $w=0.5$ [S1, unofficial].

   **Pseudocode:**
   ```python
   import numpy as np
   from scipy.sparse import lil_matrix, csr_matrix  # [G] standard sparse library
   from scipy.ndimage import distance_transform_edt  # [G] standard EDT

   def solve_constrained_smoothing(binary_arr, band_radius=4, max_iters=500, rel_tol=1e-6):
       # Step 1: Compute Signed Distance Function
       dist_pos = distance_transform_edt(~binary_arr)
       dist_neg = distance_transform_edt(binary_arr)
       distance = np.where(binary_arr, dist_pos - 0.5, -dist_neg + 0.5)
       
       # Step 2: Define Band
       band_mask = np.abs(distance) <= band_radius
       band_indices = np.argwhere(band_mask)
       num_band = len(band_indices)
       
       if num_band == 0:
           return distance
           
       # Map band indices to 0..num_band-1 for sparse matrix construction
       band_map = np.full(distance.shape, -1, dtype=int)
       for idx, (i, j, k) in enumerate(band_indices):
           band_map[i, j, k] = idx
           
       # Step 3: Build Filter Matrix
       # Construct Q matrix (3*num_band x num_band) for 3D
       Q = lil_matrix((3 * num_band, num_band))
       
       for count, (i, j, k) in enumerate(band_indices):
           # X-axis neighbors
           Q[3*count, count] = -2
           for di, dj, dk in [(-1,0,0), (1,0,0)]:
               ni, nj, nk = i+di, j+dj, k+dk
               if 0 <= ni < distance.shape[0] and 0 <= nj < distance.shape[1] and 0 <= nk < distance.shape[2]:
                   neighbor_idx = band_map[ni, nj, nk]
                   if neighbor_idx >= 0:
                       Q[3*count, neighbor_idx] = 1
                   else:
                       Q[3*count, count] += 1
               else:
                   Q[3*count, count] += 1
                   
           # Y-axis neighbors
           Q[3*count+1, count] = -2
           for di, dj, dk in [(0,-1,0), (0,1,0)]:
               ni, nj, nk = i+di, j+dj, k+dk
               if 0 <= ni < distance.shape[0] and 0 <= nj < distance.shape[1] and 0 <= nk < distance.shape[2]:
                   neighbor_idx = band_map[ni, nj, nk]
                   if neighbor_idx >= 0:
                       Q[3*count+1, neighbor_idx] = 1
                   else:
                       Q[3*count+1, count] += 1
               else:
                   Q[3*count+1, count] += 1
                   
           # Z-axis neighbors
           Q[3*count+2, count] = -2
           for di, dj, dk in [(0,0,-1), (0,0,1)]:
               ni, nj, nk = i+di, j+dj, k+dk
               if 0 <= ni < distance.shape[0] and 0 <= nj < distance.shape[1] and 0 <= nk < distance.shape[2]:
                   neighbor_idx = band_map[ni, nj, nk]
                   if neighbor_idx >= 0:
                       Q[3*count+2, neighbor_idx] = 1
                   else:
                       Q[3*count+2, count] += 1
               else:
                   Q[3*count+2, count] += 1
                   
       L = (Q.T.dot(Q)).tocsr()
       
       # Step 4: Initialize Variables
       x = distance[band_indices[:,0], band_indices[:,1], band_indices[:,2]]  # [G] standard indexing
       
       # Step 5: Set Hard Constraints
       upper_bound = np.where(x < 0, x, np.inf)
       upper_bound = np.where(np.abs(upper_bound) < 1, 0, upper_bound)
       
       lower_bound = np.where(x > 0, x, -np.inf)
       lower_bound = np.where(np.abs(lower_bound) < 1, 0, lower_bound)
       
       # Step 6: Solve Constrained Minimization
       jacobi_d = 1.0 / L.diagonal()
       jacobi_r = L.copy()
       jacobi_r.setdiag(0)
       jacobi_r = jacobi_r.tocsr()
       
       weight = 0.5
       check_each = 10
       cum_rel_tol = 1 - (1 - rel_tol)**check_each
       
       energy_now = 0.5 * np.dot(x, L.dot(x))
       
       for i in range(max_iters):
           x_1 = - jacobi_d * jacobi_r.dot(x)
           x = weight * x_1 + (1 - weight) * x
           
           # Apply constraints
           x = np.maximum(x, lower_bound)
           x = np.minimum(x, upper_bound)
           
           # Stopping criterion
           if (i + 1) % check_each == 0:
               energy_before = energy_now
               energy_now = 0.5 * np.dot(x, L.dot(x))
               if energy_before > 0 and (energy_before - energy_now) / energy_before < cum_rel_tol:
                   break
                   
       # Update distance array with smoothed band values
       distance[band_indices[:,0], band_indices[:,1], band_indices[:,2]] = x  # [G] standard indexing
       
       return distance
   ```
   [S1, unofficial]

**Edge Cases and Pitfalls:**
- Precision issues may arise if the distance values are very small; the clamping to 0 for bounds when `abs(val) < 1` helps stabilize the constraints near the zero-level set [S1, unofficial].
- The method assumes the input binary array is reasonably clean; extreme noise may require preprocessing [S1, unofficial].

## Subtopics

### [Laplacian Smoothing](3736-laplacian-smoothing.md)
Laplacian smoothing is a post-processing technique applied to polygonal meshes (typically extracted from volume data) to reduce geometric noise, jaggedness, and the "blocky" appearance caused by underlying image geometry. It operates by iteratively moving each vertex toward the average position of its immediate neighbors, effectively acting as an isotropic spatial filter that dampens high-frequency surface variations. Unlike constrained variants that preserve volume or topology strictly, standard Laplacian smoothing prioritizes local smoothness, which can lead to mesh shrinkage and detail loss if over-applied.

### [Minimal Surface Area Reconstruction from Binary Volumes](24282-minimal-surface-area-reconstruction-from-binary-volumes.md)
This method estimates a continuous embedding function $\hat{\phi}$ from a binary volume $B$ by minimizing the surface area (integral of gradient magnitude) while ensuring the zero-set of $\hat{\phi}$ correctly classifies the binary data points. It solves the ill-posed inverse problem of reconstructing a smooth level-set surface from discrete, aliased binary samples by imposing a minimal surface area regularization.

### Constrained Smoothing with Flats
A smoothing operator that preserves portions frozen by equality constraints (flat regions) and achieves smoothness in the presence of equality and inequality constraints, maintaining the connectivity of the initial isosurface [S2]. It performs arc-length re-sampling, bilaplacian smoothing, and snapping independently on each X, Y, and Z slice for fresh vertices, then combines the results from the X, Y, and Z slices for each stick using a special filter at borders [S2]. Pressing's smoothing differs from Nielson et al. [NGH*03] by using constrained bilaplacian smoothing with snapping and arc-length re-sampling per slice, rather than non-linear optimization of an energy function on polygonal curves [S2].

## Operating characteristics
- **Time Complexity:** The method involves constructing a sparse matrix and solving a linear system via Jacobi iteration [G]. The complexity depends on the number of band cells $N_b$ and the number of iterations $I$ [G]. Matrix construction is $O(N_b)$, and each Jacobi step is $O(N_b)$ due to sparsity [G]. Total time is $O(I \cdot N_b)$ [G].
- **Memory Complexity:** The sparse matrix `filterq` requires $O(N_b)$ memory [G]. The distance array and constraints require $O(V)$ memory where $V$ is the total number of voxels [G].
- **Measured Performance:** Compared to Gaussian smoothing, constrained smoothing preserves fine details and structures but is slower and requires more memory [S1, unofficial]. It is recommended for arrays smaller than $(500, 500, 500)$ [S1, unofficial].
- **Strengths:** Preserves fine details and thin structures that are often eroded by other smoothing methods [S1, unofficial]. Maintains topological connectivity [S2].
- **Limitations:** Slower than Gaussian smoothing [S1, unofficial]. Requires more memory [S1, unofficial]. Not suitable for very large volumes ($>500^3$) [S1, unofficial].
- **When to Use:** When mesh quality needs improvement while preserving fine details and topology, and the volume size is manageable [S1, unofficial].
- **When Not to Use:** For very large volumes where performance is critical, or when fine details are not a concern [S1, unofficial].

## Background
The method is based on the work by Victor Lempitsky, presented in "Surface Extraction from Binary Volumes with Higher-Order Smoothness" at CVPR 2010 [S1, unofficial]. It addresses the need for higher-order smoothness in extracted surfaces from binary volumes, offering a balance between smoothness and detail preservation [S1, unofficial].

## Sources
[S1] pmneila/PyMCubes, https://github.com/pmneila/PyMCubes, fetched 2026-10-26 (unofficial)
[S2] Pressing: Smooth Isosurfaces with Flats from Binary Grids, https://doi.org/10.1111/j.1467-8659.2007.01039.x, fetched 2026-10-26
