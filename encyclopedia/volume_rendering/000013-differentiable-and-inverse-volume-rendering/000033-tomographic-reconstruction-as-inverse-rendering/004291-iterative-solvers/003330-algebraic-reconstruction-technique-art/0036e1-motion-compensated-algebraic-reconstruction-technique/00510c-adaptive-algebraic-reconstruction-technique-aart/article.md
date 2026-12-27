# Adaptive Algebraic Reconstruction Technique (AART)
Also called: AART (Adaptative ART), Adaptative ART, Adaptive ART

## Overview
Adaptive Algebraic Reconstruction Technique (AART) is an iterative algebraic reconstruction algorithm that extends the Algebraic Reconstruction Technique (ART) by adaptively adjusting relaxation parameters for each voxel based on its contribution to the projections [S1, unofficial]. It solves the linear system $P = Rf$ for projection data $P$ and system matrix coefficients $R$ [S2, unofficial]. It differs from its parent [Motion-Compensated Algebraic Reconstruction Technique](7422-motion-compensated-algebraic-reconstruction-technique.md), which warps the volume with a displacement field before projection, by operating on static volumes and weighting updates according to voxel intensity contributions [S1, unofficial]. It differs from [Multiplicative ART](14391-multiplicative-art.md), which applies multiplicative updates with a fixed relaxation parameter, by employing additive updates with voxel-specific adaptive relaxation [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Initial estimate vector $f^{(0)}$ (size $N_e$), projection data vector $P$ (size $N_p$), system matrix $R$ (dimensions $N_p \times N_e$), where $R_{ij}$ represents the contribution of voxel $j$ to projection $i$ [S1, unofficial].
- Output: Reconstructed volume vector $f$.

**Data Structures:**
- $f$: Array of size $N_e$, storing voxel values.
- $P$: Array of size $N_p$, storing measured projection values.
- $R$: Matrix of size $N_p \times N_e$, storing ray-voxel intersection weights.
- $\lambda$: Scalar or array of size $N_e$, storing adaptive relaxation parameters.

**Parameters:**
- $N_e$: Number of voxels (elements in $f$).
- $N_p$: Number of projections (elements in $P$).
- Iteration limit: Not given in the sources. [G]

**Steps:**
1. Initialize $f^{(0)}$ (e.g., to zero or a uniform value) [G].
2. For each iteration $n = 0, 1, 2, \dots$:
   a. For each projection $i = 1, \dots, N_p$:
      i. Compute the current projection estimate for ray $i$:
         $$ P_i^{(n)} = \sum_{k=1}^{N_e} R_{ik} f_k^{(n)} $$
      ii. Compute the error for ray $i$:
          $$ e_i^{(n)} = P_i^{(n)} - P_i $$
      iii. For each voxel $j = 1, \dots, N_e$ intersected by ray $i$ (where $R_{ij} > 0$):
           1. Compute the contribution intensity of voxel $j$ to ray $i$:
              $$ y_j^{(n)} = R_{ij} f_j^{(n)} $$
           2. Compute the total intensity integration along ray $i$:
              $$ Y_i^{(n)} = \sum_{k=1}^{N_e} R_{ik} y_k^{(n)} = P_i^{(n)} $$
              Note: If $Y_i^{(n)} = 0$, set $\lambda_{ij}^{(n+1)} = 0$ to avoid division by zero [G].
           3. Compute the adaptive relaxation parameter for voxel $j$ and ray $i$:
              $$ \lambda_{ij}^{(n+1)} = \frac{y_j^{(n)}}{Y_i^{(n)}} = \frac{R_{ij} f_j^{(n)}}{\sum_{k=1}^{N_e} R_{ik} f_k^{(n)}} $$
           4. Update voxel $j$ sequentially:
              $$ f_j^{(n+1)} = f_j^{(n)} - \lambda_{ij}^{(n+1)} \left( P_i^{(n)} - P_i \right) $$
              The source formula reuses index $j$ in the summation $\sum_{j=1}^{N_e} R_{ij} f_j^{(n)}$, which denotes the projection estimate $P_i^{(n)}$ [S1, unofficial]. Updates are applied sequentially per ray as in standard ART [S1, unofficial].
3. End for $n$.

**Edge Cases and Pitfalls:**
- Division by zero: If $P_i^{(n)} = 0$, $\lambda_{ij}$ is undefined. Guard against this by setting $\lambda_{ij} = 0$ or skipping the update [G].
- Negative values: If $f_j$ becomes negative, $y_j$ becomes negative, potentially leading to instability. Clamping $f_j \ge 0$ may be necessary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def aart(R, P, f_init, max_iter=100):
    """
    R: numpy array of shape (N_p, N_e)
    P: numpy array of shape (N_p,)
    f_init: numpy array of shape (N_e,)
    max_iter: int
    Returns: f: numpy array of shape (N_e,)
    """
    N_p, N_e = R.shape
    f = f_init.copy()
    
    for n in range(max_iter):
        for i in range(N_p):
            # Compute current projection estimate for ray i
            P_i_est = 0.0
            for j in range(N_e):
                P_i_est += R[i, j] * f[j]
            
            # Compute error
            error = P_i_est - P[i]
            
            # Update voxels intersected by ray i
            for j in range(N_e):
                if R[i, j] != 0:
                    # Contribution intensity of voxel j to ray i
                    y_j = R[i, j] * f[j]
                    
                    # Total intensity along ray i (same as P_i_est)
                    Y_i = P_i_est
                    
                    # Avoid division by zero
                    if Y_i == 0:
                        lambda_ij = 0.0
                    else:
                        lambda_ij = y_j / Y_i
                    
                    # Update voxel j sequentially
                    f[j] = f[j] - lambda_ij * error
    return f
```

## Subtopics

### [Multiplicative ART](14391-multiplicative-art.md)
Uses multiplicative updates and fixed relaxation, suitable for positive data. Choose when non-negativity is critical and additive updates cause instability.

### [Algebraic Reconstruction Technique (ART)](14386-algebraic-reconstruction-technique-art.md)
Base method with constant relaxation. Choose for simplicity and baseline comparison.

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Performance: Not given in the sources.
- Strengths: Better correction efficiency for voxels with high contribution [S1, unofficial].
- Limitations: Not given in the sources.
- When to use: Not given in the sources.
- When not to use: Not given in the sources.

## Background
AART was proposed by Lu and Yin in 2004 [S1, unofficial]. It is an extension of ART that adjusts relaxation parameters adaptively to maximize correction efficiency [S1, unofficial].

## Sources
[S1] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S2] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
