# Closed-Form Scene Appearance Estimation

Also called: Global LLS System, Normal System Solution

## Overview
Closed-Form Scene Appearance Estimation estimates view-dependent spherical harmonic (SH) coefficients for mesh vertices by formulating a global weighted least-squares problem across all calibrated input views [S1, unofficial]. It differs from iterative optimization methods by providing an analytical normal system solution, utilizing adaptive regularization to handle varying directional view support, and employing a matrix-free Preconditioned Conjugate Gradient (PCG) solver to avoid explicit matrix inversion [S1, unofficial].

## How it works
**Inputs:** A textured mesh $M$ with $N_v$ vertices, $K$ calibrated RGB images $\{I_k\}_{k=1}^K$, SH degree $L$ (typically up to order 2 for real-time constraints), regularization strengths $\gamma_s$ (supported) and $\gamma_u$ (under-supported), and solver parameters (tolerance $\delta$, max iterations $T_{max}$) [S1, unofficial].
**Outputs:** Estimated SH coefficients $X^*$ for each vertex [S1, unofficial].

**Data Structures:**
*   **Rasterization Records ($R$):** Stores per-pixel data including vertex indices $i_{s,k,r}$, SH basis features $\phi_{s,k,r}$, and confidence weights $w_{k,r}$ [S1, unofficial].
*   **Global Matrices:**
    *   $A \in \mathbb{R}^{(K \cdot H \cdot W) \times (q N_v)}$: The design matrix, where $q$ is the number of SH coefficients per vertex and $N_v$ is the number of vertices [S1, unofficial].
    *   $B \in \mathbb{R}^{(K \cdot H \cdot W) \times 3}$: The observation matrix containing RGB pixel values [S1, unofficial].
    *   $W \in \mathbb{R}^{(K \cdot H \cdot W) \times (K \cdot H \cdot W)}$: A diagonal matrix of confidence weights [S1, unofficial].
    *   $\Lambda \in \mathbb{R}^{(q N_v) \times (q N_v)}$: Block-diagonal regularization matrix [S1, unofficial].

**Steps:**

1.  **Initialization:** Initialize rasterization records $R$ and view counts $\{n^v_i\}_{i=1}^{N_v}$ to zero [S1, unofficial].
2.  **Per-View Rasterization:** For each view $k = 1 \dots K$:
    a. Rasterize mesh $M$ to establish pixel-to-triangle correspondence and initialize per-view matrix $A_k$ [S1, unofficial].
    b. For each valid pixel $p_{k,r}$:
        i. Retrieve the SH features $\{i_{s,k,r}, \lambda_{s,k,r}\}_{s=0}^2$ associated with the covering triangle/vertex [S1, unofficial].
        ii. Compute the SH basis evaluation: $\phi_{s,k,r} \leftarrow \lambda_{s,k,r} Y(d_k)$, where $Y(d_k)$ is the SH basis vector for direction $d_k$ [S1, unofficial].
        iii. Set the row in $A_k$ corresponding to pixel $r$ and vertex index $i_{s,k,r}$: $[A_k]_{r, i_{s,k,r}} \leftarrow (\phi_{s,k,r})^\top$ [S1, unofficial].
        iv. Compute confidence weight $w_{k,r}$ based on viewing angle (e.g., grazing angle down-weighting) [S1, unofficial].
        v. Store $\{i_{s,k,r}, \phi_{s,k,r}\}_{s=0}^2$ and $w_{k,r}$ in $R$ [S1, unofficial].
    c. Construct observation vector $B_k \leftarrow [I_k(p_{k,1}) \dots I_k(p_{k,HW})]^\top$ [S1, unofficial].
    d. Construct weight matrix $W_k \leftarrow \text{diag}(w_{k,1}, \dots, w_{k,HW})$ [S1, unofficial].
    e. Update view counts $\{n^v_i\}$ based on which vertices contributed to valid pixels [S1, unofficial].
3.  **Global Assembly:**
    a. Assemble global matrices: $A \leftarrow [A_1^\top \dots A_K^\top]^\top$, $B \leftarrow [B_1^\top \dots B_K^\top]^\top$, $W \leftarrow \text{blkdiag}(W_1, \dots, W_K)$ [S1, unofficial].
4.  **Regularization Construction:**
    a. For each vertex $i = 1 \dots N_v$:
        i. Construct regularization block $\Lambda_i$ using the view count $n^v_i$, $\gamma_s$, and $\gamma_u$ [S1, unofficial].
    b. Assemble $\Lambda \leftarrow \text{blkdiag}(\Lambda_1, \dots, \Lambda_{N_v})$ [S1, unofficial].
5.  **Normal System Formation:**
    a. Compute $H \leftarrow A^\top W A + \Lambda$ [S1, unofficial].
    b. Compute $G \leftarrow A^\top W B$ [S1, unofficial].
    c. The system to solve is $H X^* = G$ [S1, unofficial].
6.  **Solution:** Solve for $X^*$ using a matrix-free PCG solver (see Pseudocode). Do not explicitly compute $H^{-1}$ [S1, unofficial].

**Formulas:**
*   **Normal System:**
    $$X^\star = \arg \min_X \| W^{1/2} (A X - B) \|_2^2 + \| \Lambda^{1/2} X \|_2^2$$
    Leading to:
    $$H X^\star = G, \quad H = A^\top W A + \Lambda, \quad G = A^\top W B$$
    Where $H \in \mathbb{R}^{qN_v \times qN_v}$ and $G \in \mathbb{R}^{qN_v \times 3}$ [S1, unofficial].
*   **Gradient-Guided Densification (Preprocessing):**
    To improve spatial resolution, triangles are subdivided based on image-space variation:
    $$S_j \triangleq \sum_{k=1}^K \sum_{p \in \Omega_{k,j}} \|\nabla I_k(p)\|^2$$
    Triangles with large $S_j$ are selected for subdivision [S1, unofficial].

**Parameters:**
*   $\gamma_s$: Supported SH regularization strength. Typical value: $0 < \gamma_s \ll \gamma_u$ [S1, unofficial].
*   $\gamma_u$: Under-supported SH regularization strength. Typical value: $\gamma_u \gg \gamma_s$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Explicit Inversion:** Explicitly forming $H^{-1}$ is computationally expensive for large scenes. The method avoids this by using a matrix-free PCG solver [S1, unofficial].
*   **Positive Definiteness:** The adaptive SH regularization assigns either $\gamma_s$ or $\gamma_u$ to every SH coefficient, ensuring $\Lambda \succ 0$. Combined with $W \succ 0$, this guarantees $H \succ 0$ and a unique global minimizer [S1, unofficial].
*   **View Support:** Vertices with zero view support ($n^v_i = 0$) are handled by the regularization term $\Lambda$, which remains positive definite [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def closed_form_appearance_estimation(mesh, images, gamma_s, gamma_u, delta, t_max):
    """
    Estimates SH coefficients for mesh vertices using global least squares.
    """
    N_v = mesh.num_vertices()
    K = len(images)
    H_img, W_img = images[0].shape[:2]
    q = 9  # SH coefficients per vertex for degree 2 (1+3+5)
    n_view = [0] * N_v
    R = []
    
    # Storage for global sparse matrix in COO format
    A_rows, A_cols, A_vals = [], [], []
    B_rows, W_vals = [], []

    # 1. Per-View Rasterization and Assembly
    for k in range(K):
        I_k = images[k]
        for r in range(H_img * W_img):
            pixel = I_k[r]
            vertex_idx, lambdas, directions = rasterize_pixel(mesh, k, r)
            
            row_idx = k * H_img * W_img + r
            for s in range(3):  # s = 0, 1, 2 bands
                phi = lambdas[s] * spherical_harmonic_basis(directions[s], degree=2)
                # Fill q coefficients per vertex for this band
                for c in range(q // 3):
                    col_idx = vertex_idx * q + s * (q // 3) + c
                    A_rows.append(row_idx)
                    A_cols.append(col_idx)
                    A_vals.append(phi)
                n_view[vertex_idx] += 1
            
            B_rows.append(pixel)
            w = compute_confidence_weight(pixel, directions)
            W_vals.append(w)
            R.append((vertex_idx, lambdas, directions, w))

    # 2. Global Assembly
    A = sparse_coo_to_csr(A_rows, A_cols, A_vals, (K * H_img * W_img, q * N_v))
    B = list_to_array(B_rows)
    W_diag = W_vals

    # 3. Regularization Construction
    Lambda_blocks = []
    for i in range(N_v):
        n = n_view[i]
        gamma = gamma_s if n > 0 else gamma_u
        Lambda_blocks.append(build_lambda_block(gamma, q))
    Lambda = block_diag(Lambda_blocks)

    # 4. Normal System Components
    W_B = scale_cols(W_diag, B)
    G = mat_vec_mul(A.T, W_B)

    # 5. Solve via PCG
    X_star = triangle_pcg(A, W_diag, Lambda, G, delta, t_max)
    return X_star

def triangle_pcg(A, W_diag, Lambda, G, delta, t_max):
    """
    Matrix-free PCG solver for H X = G.
    H = A^T W A + Lambda.
    """
    N = G.shape[0]
    X_star = zeros((N, 3))
    for channel in range(3):
        g = G[:, channel]
        x = zeros(N)
        r = g.copy()
        z = solve_preconditioner(Lambda, r)
        p = z.copy()
        rz = dot(r, z)
        eta = dot(g, g)

        for t in range(t_max):
            h = triangle_normal(A, W_diag, Lambda, p)
            alpha = rz / dot(p, h)
            x = x + alpha * p
            r = r - alpha * h
            if dot(r, r) <= delta**2 * eta:
                break
            z = solve_preconditioner(Lambda, r)
            rz_new = dot(r, z)
            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new
        X_star[:, channel] = x
    return X_star

def triangle_normal(A, W_diag, Lambda, p):
    """Computes H @ p = (A^T W A + Lambda) @ p."""
    Ap = mat_vec_mul(A, p)
    W_Ap = scale_cols(W_diag, Ap)
    return add(mat_vec_mul(A.T, W_Ap), mat_vec_mul(Lambda, p))

def solve_preconditioner(Lambda, r):
    """Diagonal preconditioner approximation for block-diagonal Lambda [G]."""
    diag_L = [Lambda[i][i] for i in range(len(Lambda))]
    return [r[i] / max(diag_L[i], 1e-8) for i in range(len(r))]

# Helper stubs for standard operations (defined per self-contained rule)
def rasterize_pixel(mesh, k, r): ...
def spherical_harmonic_basis(d, degree): ...
def compute_confidence_weight(pixel, directions): ...
def build_lambda_block(gamma, q): ...
def sparse_coo_to_csr(rows, cols, vals, shape): ...
def list_to_array(lst): ...
def scale_cols(W_diag, M): ...
def zeros(shape): ...
def dot(a, b): ...
def mat_vec_mul(M, v): ...
def add(a, b): ...
```

## Subtopics

### First-order Spherical Harmonics Distillation
Distills SH coefficients into a simpler representation for faster rendering. Not given in the sources. [Link](9467-first-order-spherical-harmonics-distillation.md)

### Explicit Camera Jacobian Derivation
Provides analytical gradients for camera parameters. Not given in the sources. [Link](10077-explicit-camera-jacobian-derivation.md)

### Efficient Multi-View Training for 3D Gaussian Splatting
Optimizes the training pipeline for multiple views. Not given in the sources. [Link](13982-efficient-multi-view-training-for-3d-gaussian-splatting.md)

### Spherical Harmonics Vector Quantization
Reduces SH coefficient storage via quantization. Not given in the sources. [Link](14181-spherical-harmonics-vector-quantization.md)

### Adaptive SH Regularization
The core regularization strategy used in this method. Not given in the sources. [Link](16786-adaptive-sh-regularization.md)

### Geometry-Guided Appearance Modeling
Uses geometry to constrain appearance. Not given in the sources. [Link](20876-geometry-guided-appearance-modeling.md)

## Operating characteristics
*   **Time Complexity:** The global LLS solve is dominated by PCG iterations. Setup is $O(KHWq^2 + N_v q^3)$. Each PCG iteration is $O(KHWq + N_v q^2)$. Total solve time is $T_{solve} = O(KHWq^2 + N_v q^3) + O(T_{pcg}(KHWq + N_v q^2)) + O(KHWq + N_v q)$ [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method originates from "CF-Splat: Closed-Form Triangle Splatting with Mesh Priors" [S1, unofficial]. It formulates a global weighted least-squares problem to jointly fit RGB observations from all calibrated views while down-weighting grazing-angle observations and adaptively constraining SH bands according to directional vertex support [S1, unofficial].

## Sources
[S1] CF-Splat: Closed-Form Triangle Splatting with Mesh Priors, https://arxiv.org/abs/2610.22108, fetched 2026-10-29 (unofficial)
