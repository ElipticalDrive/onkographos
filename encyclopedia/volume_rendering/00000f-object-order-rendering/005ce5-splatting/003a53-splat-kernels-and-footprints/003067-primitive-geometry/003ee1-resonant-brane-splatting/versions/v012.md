# Resonant Brane Splatting

Also called: Brane, Brane Primitive, Brane Splatting, Resonant Brane

## Overview
Resonant Brane Splatting (RBS) is a feedforward arbitrary-scale super-resolution (ASR) framework that replaces standard flat, single-color 2D Gaussian primitives with 'Branes' [S1, unofficial]. Branes are expressive primitives that emit spatially varying colors by augmenting a Gaussian envelope with internal Gaussian-Hermite modes, allowing a single primitive to model local contrast, sharp edges, and complex textures without requiring dense overlapping splats [S1, unofficial]. Unlike siblings like [Circle Splat Rendering](2981-circle-splat-rendering.md) or [Tetrahedral Splatting](3181-tetrahedral-splatting.md) which rely on geometric shape or volume integration, RBS distinguishes itself by assigning an RGB-valued coefficient to each Hermite mode, making the emitted color vary spatially within the primitive footprint rather than remaining constant [S1, unofficial].

## How it works
**Inputs:** Low-resolution input image $I_{LR} \in \mathbb{R}^{H \times W \times 3}$, target scale factor $s \in \mathbb{R}^+$, and network parameters [S1, unofficial].
**Outputs:** Super-resolved image $I_{SR} \in \mathbb{R}^{H_{SR} \times W_{SR} \times 3}$ where $H_{SR} = \lfloor Hs \rfloor$ and $W_{SR} = \lfloor Ws \rfloor$ [S1, unofficial].

**Data Structures:**
Each Brane primitive $k$ is defined by a state vector $\Phi_k$ predicted from a feature vector $f_k$ [S1, unofficial]. The layout is:
$$ \Phi_k = [\Delta x_k, \Delta y_k, \sigma_{x,k}, \sigma_{y,k}, \rho_k, \alpha_k, \mathbf{C}_{0,0,k}, \dots, \mathbf{C}_{N,M,k}] $$
Fields:
- $\Delta x_k, \Delta y_k$: Anchoring offsets (float) [S1, unofficial].
- $\sigma_{x,k}, \sigma_{y,k}$: Scale parameters (float) [S1, unofficial].
- $\rho_k$: Rotation angle (float) [S1, unofficial].
- $\alpha_k$: Opacity (float) [S1, unofficial].
- $\mathbf{C}_{n,m,k} \in \mathbb{R}^3$: Color coefficients for each mode $(n,m)$ (float) [S1, unofficial].

**Numbered Steps:**

1.  **Feature Extraction and Upsampling:** A neural backbone (e.g., EDSR or RDN with Transformer refinement) extracts a dense feature map $\hat{F} \in \mathbb{R}^{\hat{H} \times \hat{W} \times C}$ from $I_{LR}$ [S1, unofficial]. This map is optionally upsampled by factor $u$ to $F \in \mathbb{R}^{H' \times W' \times C}$, where $H' = u\hat{H}$ and $W' = u\hat{W}$ [S1, unofficial]. The number of primitives is $K = H'W'$ [S1, unofficial].
2.  **Prediction:** For each feature vector $f_k$ in $F$, an MLP head predicts the full Brane state $\Phi_k$ [S1, unofficial].
    -   **Anchoring:** The $k$-th Brane is initially anchored at the center of its feature grid cell $(x_k^{\text{ref}}, y_k^{\text{ref}}) = (\frac{j + 0.5}{W'}, \frac{i + 0.5}{H'})$ [S1, unofficial]. An MLP predicts continuous offsets $\Delta x_k, \Delta y_k$ [S1, unofficial]. Final center coordinates are:
        $$ x_k = x_k^{\text{ref}} + \frac{\Delta x_k}{W'}, \quad y_k = y_k^{\text{ref}} + \frac{\Delta y_k}{H'} $$
    -   **Footprint & Opacity:** Scales, rotation, and opacity are predicted via separate MLP heads:
        $$ (\sigma_{x,k}, \sigma_{y,k}) = \text{sigmoid}(\text{MLP}_{\theta_3}(f_k)) $$
        $$ \rho_k = \pi \tanh(\text{MLP}_{\theta_4}(f_k)) $$
        $$ \alpha_k = \text{sigmoid}(\text{MLP}_{\theta_5}(f_k)) $$
    -   **Mode Colors:** Raw mode colors $\tilde{\mathbf{C}}_k \in \mathbb{R}^{3L}$ are predicted, where $L = (N + 1)(M + 1)$ is the total number of modes [S1, unofficial]. Reshaped into coefficients $\tilde{\mathbf{c}}_k^{n,m} \in \mathbb{R}^3$, they are constrained:
        $$ \mathbf{c}_k^{n,m} = \begin{cases} \text{sigmoid}(\tilde{\mathbf{c}}_k^{n,m}), & n=0, m=0 \\ \tanh(\tilde{\mathbf{c}}_k^{n,m}), & \text{otherwise} \end{cases} $$
        The zero-order mode $\mathbf{c}_{0,0,k}$ defines the base color, while higher-order modes act as signed residuals [S1, unofficial].
3.  **Rasterization:** For each target pixel $(u, v)$ in the output image:
    -   Project to normalized coordinates: $(u_{\text{norm}}, v_{\text{norm}}) = (\frac{u + 0.5}{W_{SR}}, \frac{v + 0.5}{H_{SR}})$ [S1, unofficial].
    -   Compute displacement from Brane center: $(\delta x_k, \delta y_k) = (u_{\text{norm}} - x_k, v_{\text{norm}} - y_k)$ [S1, unofficial].
    -   Map to local canonical coordinates $(x'_k, y'_k)$ via inverse rotation and scaling:
        $$ \begin{pmatrix} x'_k \\ y'_k \end{pmatrix} = \begin{pmatrix} \frac{1}{\sigma_{x,k}} & 0 \\ 0 & \sigma_{y,k} \end{pmatrix} \begin{pmatrix} \cos \rho_k & \sin \rho_k \\ -\sin \rho_k & \cos \rho_k \end{pmatrix} \begin{pmatrix} \delta x_k \\ \delta y_k \end{pmatrix} $$
    -   Evaluate the Brane emission function $\mathcal{B}_k(x'_k, y'_k)$ and accumulate:
        $$ \mathbf{C}(u, v) = \sum_{k=1}^K \mathcal{B}_k(x'_k, y'_k) $$
        where the Brane emission is:
        $$ \mathcal{B}(x, y) = \alpha E(x, y) \sum_{n=0}^N \sum_{m=0}^M \mathbf{c}_{n,m} \Psi_{n,m}(x, y) $$
        $E(x, y) = \exp(-\frac{x^2 + y^2}{2})$ is the Gaussian envelope. $\Psi_{n,m}(x,y) = \bar{H}_n(x)\bar{H}_m(y)$ is the 2D mode, with $\bar{H}_n(z)$ being the normalized physicist's Hermite polynomial:
        $$ \bar{H}_n(z) = \frac{1}{\sqrt{2^n n!}} H_n(z) $$
        $H_n(z)$ is computed recursively: $H_0(z) = 1$, $H_1(z) = 2z$, $H_n(z) = 2z H_{n-1}(z) - 2(n-1) H_{n-2}(z)$ for $n > 1$ [S1, unofficial].
4.  **Culling (Optimization):** To avoid $O(K H_{SR} W_{SR})$ complexity, a dual culling strategy is used [S1, unofficial]:
    -   **Bounding Box Culling:** Only evaluate Branes within a bounding box fraction $d_{max}$ of the pixel in normalized space [S1, unofficial].
    -   **Quantum Turning Point Culling:** Discard Branes where $x'_k^2 + y'_k^2 > R_{max}^2$, with $R_{max} = \sqrt{2n_{max} + 1}$ and $n_{max} = \max(N, M)$ [S1, unofficial]. Beyond this radius, mode contribution decays exponentially [S1, unofficial].

**Parameters:**
-   $N, M$: Maximum degrees of Gaussian-Hermite modes. Typical value: $N = M = 3$ [S1, unofficial].
-   $u$: Upsampling factor. Tested values: $\{1, 2, 4\}$ [S1, unofficial].
-   $d_{max}$: Bounding box fraction for culling. Not given in the sources.
-   $R_{max}$: Canonical space boundary radius. Defined as $\sqrt{2n_{max} + 1}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Numerical Instability:** Higher-order Hermite polynomials grow rapidly. Using normalized Hermite polynomials $\bar{H}_n(z)$ removes dominant degree-dependent growth, ensuring stability [S1, unofficial].
-   **Aliasing:** Training strictly on scales $s \in U(1, 4)$ fails to suppress oscillations in smooth regions at higher scales [S1, unofficial].

## Subtopics

### Sparsity Loss (Resonant Brane Splatting)
An explicit regularization term added to the training objective to enforce sparsity in the Hermite mode coefficients, preventing excessive vibration (aliasing) in smooth regions [S1, unofficial]. The loss is computed as:
$$ L_{\text{sparse}} = \lambda_{\text{sparse}} \cdot \frac{1}{K} \cdot \sum_{k=1}^{K} \sum_{n+m>0} \|\mathbf{c}_{n,m,k}\|_1 $$
where $\lambda_{\text{sparse}}$ is the sparsity weight and $K$ is the number of channels (RGB) [S1, unofficial]. An aggressive value of $0.1$ stifles details [S1, unofficial]. This explicitly enforces energy awareness otherwise achieved implicitly through fine-tuning on a wider scale distribution [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Naive evaluation requires $O(K H_{SR} W_{SR})$ operations. Optimized via CUDA rasterizer with dual culling, reducing effective complexity by skipping negligible regions [S1, unofficial].
-   **Memory Complexity:** Determined by the number of primitives $K = uH\hat{W}$ and the size of the state vector $\Phi_k$, which scales with $(N+1)(M+1)$ color coefficients [S1, unofficial].
-   **Measured Performance:** Rmax culling accelerates rendering up to 65% without quality loss [S1, unofficial]. RBS achieves superior speed-quality trade-off than prior GS methods [S1, unofficial].
-   **Strengths:** Models high frequencies internally, reducing the need for dense overlapping splats. Single primitive can model local contrast, edges, and multi-colored textures [S1, unofficial].
-   **When to use:** Arbitrary-scale super-resolution where high-frequency detail reconstruction is critical and computational efficiency is desired [S1, unofficial].

## Background
Resonant Brane Splatting (RBS) was introduced as a feedforward Arbitrary-Scale Super-Resolution (ASR) framework [S1, unofficial]. It builds on the expressive Gaussian-Hermite primitive but differs in appearance representation from methods like 2DGH [54], which use Hermite functions to modulate spatial opacity/support while keeping color constant [S1, unofficial]. RBS assigns RGB-valued coefficients to each Hermite mode, making the emitted color vary spatially within the primitive footprint [S1, unofficial]. It is used in ASR benchmarks, compared against implicit and explicit methods [S1, unofficial].

## Sources
[S1] Resonant Brane Splatting for Arbitrary-Scale Super-Resolution, https://doi.org/10.48550/arXiv.2606.29453, fetched 2026-10-30 (unofficial)
