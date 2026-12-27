# Entropy-based Seeding

Also called: Information-Theoretic Streamline Seeding, Shannon Entropy Seeding

## Overview
Entropy-based Seeding is a method for selecting streamline seed locations in 3D vector fields by using Shannon’s entropy to measure local information content [S1]. It places seeds proportionally to entropy values to quantitatively capture critical flow features, such as turbulent cores, ensuring important regions are densely sampled [S1].

## How it works
**Inputs:** A 3D vector field $V$ [S1].
**Outputs:** A set of streamlines traced from the placed seeds [S1].

**Data Structures:**
*   **Entropy Volume:** A 3D scalar grid of the same resolution as the input vector field, storing $H(x)$ for each voxel [S1].
*   **Seed List:** A collection of 3D coordinates $(x, y, z)$ where streamlines originate [S1].

**Parameters:**
*   **Number of bins ($n$):** The number of partitions for vector quantization [S1]. The number of bins and the size of the local neighborhood are set as suggested by Xu et al. [XLS10] [S1].
*   **Neighborhood radius ($r$):** The spatial extent around each voxel used to compute local entropy [S1]. The number of bins and the size of the local neighborhood are set as suggested by Xu et al. [XLS10] [S1].
*   **Integration method:** Fourth-order Runge-Kutta [S1].

**Steps:**

1.  **Calculate Local Entropy Field:** For each voxel in the vector field, compute the local Shannon entropy $H(x)$ based on the distribution of vectors in its neighborhood [S1]. The entropy of a discrete random variable $X$ is defined as [S1]:
    $$ H(x) = - \sum_{x_i \in X} p(x_i) \log_2 p(x_i) $$
    Where $p(x_i)$ is the probability mass function for bin $x_i$ [S1]. This probability is approximated by creating a histogram of vectors in the local neighborhood using vector quantization [Leo06]:
    $$ p(x_i) = \frac{C(x_i)}{\sum_{j=1}^{n} C(x_j)} $$
    Here, $C(x_i)$ is the number of vectors falling into bin $x_i$, and $n$ is the total number of bins [S1].

2.  **Determine Seed Probabilities:** Set the probability of seeding at each voxel to be proportional to its scalar value in the computed entropy volume [S1].

3.  **Place Seeds:** Place a sufficient number of seeds in the field based on the probability associated with each voxel to cover as many important areas as possible [S1].

4.  **Trace Streamlines:** Trace streamlines from the placed seeds using fourth-order Runge-Kutta integration [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def entropy_based_seeding(vector_field, num_bins, radius):
    """
    vector_field: 3D list of vectors (Vx, Vy, Vz)
    num_bins: integer, number of bins for vector quantization
    radius: integer, half-extent of the local neighborhood
    """
    nx, ny, nz = len(vector_field), len(vector_field[0]), len(vector_field[0][0])
    entropy_volume = [[[0.0] * nz for _ in range(ny)] for _ in range(nx)]
    
    # [G] Standard vector quantization partitions vectors into bins.
    def vector_quantize(v, n):
        # Simple deterministic 3D grid quantization [G]
        scale = 1.0 / n
        bx = max(0, min(n - 1, int((v[0] + 1.0) * scale)))
        by = max(0, min(n - 1, int((v[1] + 1.0) * scale)))
        bz = max(0, min(n - 1, int((v[2] + 1.0) * scale)))
        return (bx * n * n + by * n + bz) % n

    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                local_vectors = []
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        for dz in range(-radius, radius + 1):
                            vx, vy, vz = x + dx, y + dy, z + dz
                            if 0 <= vx < nx and 0 <= vy < ny and 0 <= vz < nz:
                                local_vectors.append(vector_field[vx][vy][vz])
                
                if len(local_vectors) == 0:
                    entropy_volume[x][y][z] = 0.0
                    continue
                    
                bin_counts = [0] * num_bins
                for v in local_vectors:
                    idx = vector_quantize(v, num_bins)
                    bin_counts[idx] += 1
                    
                total_vectors = sum(bin_counts)
                entropy = 0.0
                for count in bin_counts:
                    if count > 0:
                        p = count / total_vectors
                        entropy -= p * math.log2(p)
                        
                entropy_volume[x][y][z] = entropy
                
    # Step 2 & 3: Place Seeds
    seeds = []
    total_entropy = sum(entropy_volume[x][y][z] for x in range(nx) for y in range(ny) for z in range(nz))
    
    # [G] Target seed count is implementation-dependent
    N_seeds = 1000 
    
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                p_seed = entropy_volume[x][y][z] / total_entropy if total_entropy > 0 else 0.0
                if random.random() < p_seed * N_seeds:
                    seeds.append((x, y, z))
                    
    # Step 4: Trace Streamlines
    streamlines = []
    for seed in seeds:
        # [G] Fourth-order Runge-Kutta integration traces the streamline
        line = trace_streamline_rk4(vector_field, seed)
        streamlines.append(line)
        
    return streamlines

def trace_streamline_rk4(field, start, dt=0.1, steps=100):
    """Standard fourth-order Runge-Kutta integration [G]"""
    line = [start]
    x, y, z = start
    for _ in range(steps):
        k1 = field[x][y][z]
        k2 = field[max(0, min(len(field)-1, x + k1[0]*dt/2))][max(0, min(len(field[0])-1, y + k1[1]*dt/2))][max(0, min(len(field[0][0])-1, z + k1[2]*dt/2))]
        k3 = field[max(0, min(len(field)-1, x + k2[0]*dt/2))][max(0, min(len(field[0])-1, y + k2[1]*dt/2))][max(0, min(len(field[0][0])-1, z + k2[2]*dt/2))]
        k4 = field[max(0, min(len(field)-1, x + k3[0]*dt))][max(0, min(len(field[0])-1, y + k3[1]*dt))][max(0, min(len(field[0][0])-1, z + k3[2]*dt))]
        x += (k1[0] + 2*k2[0] + 2*k3[0] + k4[0]) * dt / 6
        y += (k1[1] + 2*k2[1] + 2*k3[1] + k4[1]) * dt / 6
        z += (k1[2] + 2*k2[2] + 2*k3[2] + k4[2]) * dt / 6
        line.append((x, y, z))
    return line
```

**Edge Cases and Pitfalls:**
*   **Zero Vectors:** If a neighborhood contains no vectors, entropy is undefined or zero [G]. The pseudocode handles this by setting entropy to 0.0 [G].
*   **Bin Count Selection:** The choice of $n$ (number of bins) significantly impacts the entropy value [G]. The sources defer to Xu et al. [XLS10] for specific suggestions [S1].
*   **Neighborhood Size:** The spatial extent of the neighborhood affects the smoothness and locality of the entropy field [G]. The sources defer to Xu et al. [XLS10] for specific suggestions [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Quantitatively captures critical flow features; emphasizes important regions with high entropy (e.g., turbulent cores) [S1].
*   **Limitations:** The number of streamlines generated in the first step can be large, necessitating a subsequent clustering step [S1].

## Background
*   **Origin:** Proposed by C.-K. Chen, S. Yan, H. Yu, N. Max & K.-L. Ma in "An Illustrative Visualization Framework for 3D Vector Fields" [S1].
*   **History:** The method builds upon the concept of Shannon’s entropy in information theory [S1] and uses vector quantization techniques proposed by Leopardi [Leo06]. It relies on parameter suggestions from Xu et al. [XLS10] [S1].
*   **Usage:** Used as the first step in an illustrative visualization framework, followed by streamline clustering to simplify the large number of generated streamlines [S1].

## Sources
[S1] An Illustrative Visualization Framework for 3D Vector Fields, http://vis.cs.ucdavis.edu/papers/pg2011paper.pdf, fetched 2026-10-29
