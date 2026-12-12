# Resonant Brane Splatting

Also called: Brane, Brane Primitive, Brane Splatting, Resonant Brane

## Overview
Resonant Brane Splatting (RBS) is a feedforward arbitrary-scale super-resolution (ASR) framework that replaces flat, single-color 2D Gaussians with 'Branes' [S1, unofficial]. Branes are expressive primitives that emit spatially varying colors by augmenting a Gaussian envelope with internal Gaussian-Hermite modes, allowing a single primitive to model local contrast, sharp edges, and complex textures without requiring dense overlapping splats [S1, unofficial]. Unlike 2DGH [54], which uses Gaussian-Hermite functions to modulate the spatial opacity/support profile while keeping color constant, RBS assigns an RGB-valued coefficient to each Hermite mode, making the emitted color vary spatially within the primitive footprint [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Low-resolution image $I_{LR} \in \mathbb{R}^{H \times W \times 3}$ and a continuous target scale factor $s \in \mathbb{R}^+$ [S1, unofficial].
*   **Output:** Super-resolved image $I_{SR} \in \mathbb{R}^{H_{SR} \times W_{SR} \times 3}$, where $H_{SR} = \lfloor Hs \rfloor$ and $W_{SR} = \lfloor Ws \rfloor$ [S1, unofficial].

**Data Structures:**
Each Brane primitive $k$ is defined by a state vector $\Phi_k$ predicted from a feature vector $f_k$ [S1, unofficial]. The layout is:
$$ \Phi_k = [\Delta x_k, \Delta y_k, \sigma_{x,k}, \sigma_{y,k}, \rho_k, \alpha_k, \mathbf{C}_{0,0,k}, \dots, \mathbf{C}_{N,M,k}] $$
Fields:
*   $\Delta x_k, \Delta y_k$: Anchoring offsets (float) [S1, unofficial].
*   $\sigma_{x,k}, \sigma_{y,k}$: Scale parameters (float) [S1, unofficial].
*   $\rho_k$: Rotation angle (float) [S1, unofficial].
*   $\alpha_k$: Opacity (float) [S1, unofficial].
*   $\mathbf{C}_{n,m,k} \in \mathbb{R}^3$: Color coefficients for each mode $(n,m)$ (float) [S1, unofficial].

**Numbered Steps:**

1.  **Feature Extraction and Upsampling:**
    A neural backbone extracts a dense feature map $\hat{F} \in \mathbb{R}^{\hat{H} \times \hat{W} \times C}$ from $I_{LR}$ [S1, unofficial]. This map is optionally upsampled by factor $u$ to $F \in \mathbb{R}^{H' \times W' \times C}$, where $H' = u\hat{H}$ and $W' = u\hat{W}$ [S1, unofficial]. The number of primitives is $K = H'W'$ [S1, unofficial].

2.  **Brane Parameter Prediction:**
    For each feature vector $f_k$ in $F$, an MLP head predicts the Brane state $\Phi_k$ [S1, unofficial].
    *   **Anchoring:** The $k$-th Brane is initially anchored at the center of its feature grid cell:
        $$ (x_k^{\text{ref}}, y_k^{\text{ref}}) = \left( \frac{j + 0.5}{W'}, \frac{i + 0.5}{H'} \right) $$
        Continuous offsets $\Delta x_k, \Delta y_k$ are predicted via $\text{MLP}_{\theta_1}(f_k)$ [S1, unofficial]. Final center coordinates are:
        $$ x_k = x_k^{\text{ref}} + \frac{\Delta x_k}{W'}, \quad y_k = y_k^{\text{ref}} + \frac{\Delta y_k}{H'} $$
    *   **Footprint & Opacity:** Scales and opacity are predicted via $\text{MLP}_{\theta_3}$ and $\text{MLP}_{\theta_5}$ with sigmoid activation:
        $$ (\sigma_{x,k}, \sigma_{y,k}) = \text{sigmoid}(\text{MLP}_{\theta_3}(f_k)) $$
        $$ \alpha_k = \text{sigmoid}(\text{MLP}_{\theta_5}(f_k)) $$
        Rotation $\rho_k$ is predicted via $\text{MLP}_{\theta_4}$ with tanh activation, scaled by $\pi$:
        $$ \rho_k = \pi \tanh(\text{MLP}_{\theta_4}(f_k)) $$
    *   **Mode Colors:** Raw mode colors $\tilde{\mathbf{C}}_k \in \mathbb{R}^{3L}$ are predicted via $\text{MLP}_{\theta_2}(f_k)$, where $L = (N+1)(M+1)$ is the total number of modes [S1, unofficial]. The coefficients $\mathbf{c}_k^{n,m}$ are constrained:
        $$ \mathbf{c}_k^{n,m} = \begin{cases} \text{sigmoid}(\tilde{\mathbf{c}}_k^{n,m}), & n=0, m=0 \\ \tanh(\tilde{\mathbf{c}}_k^{n,m}), & \text{otherwise} \end{cases} $$
        The zero-order mode $\mathbf{c}_{0,0,k}$ defines the base color (positive range), while higher-order modes are signed residuals [S1, unofficial].

3.  **Rasterization (Culling and Evaluation):**
    For each target pixel $(u, v)$ in the output image:
    *   **Normalization:** Map pixel to normalized coordinates:
        $$ (u_{\text{norm}}, v_{\text{norm}}) = \left( \frac{u + 0.5}{W_{SR}}, \frac{v + 0.5}{H_{SR}} \right) $$
    *   **Candidate Selection:** Compute displacement $(\delta x_k, \delta y_k) = (u_{\text{norm}} - x_k, v_{\text{norm}} - y_k)$ [S1, unofficial]. Select Branes where $|\delta x_k| < d_{max}$ and $|\delta y_k| < d_{max}$, where $d_{max}$ is a bounding box fraction in normalized space [S1, unofficial].
    *   **Quantum Turning Point Culling:** For candidates, compute canonical coordinates $(x'_k, y'_k)$:
        $$ \begin{pmatrix} x'_k \\ y'_k \end{pmatrix} = \begin{pmatrix} \frac{1}{\sigma_{x,k}} & 0 \\ 0 & \sigma_{y,k} \end{pmatrix} \begin{pmatrix} \cos \rho_k & \sin \rho_k \\ -\sin \rho_k & \cos \rho_k \end{pmatrix} \begin{pmatrix} \delta x_k \\ \delta y_k \end{pmatrix} $$
        Discard Branes where $x'_k^2 + y'_k^2 > R_{max}^2$, where $R_{max} = \sqrt{2n_{max} + 1}$ and $n_{max} = \max(N, M)$ [S1, unofficial].
    *   **Adaptive Mode Culling:** For surviving Branes, iterate through Hermite coefficients $\mathbf{c}_{n,m,k}$. If $||\mathbf{c}_{n,m,k}|| < 10^{-4}$, skip the evaluation of the Hermite basis function and color accumulation for that mode [S1, unofficial].
    *   **Color Accumulation:** Compute the Brane emission $\mathcal{B}_k(x'_k, y'_k)$:
        $$ \mathcal{B}_k(x'_k, y'_k) = \alpha_k E(x'_k, y'_k) \sum_{n=0}^N \sum_{m=0}^M \mathbf{c}_{n,m,k} \bar{H}_n(x'_k) \bar{H}_m(y'_k) $$
        where $E(x, y) = \exp\left(-\frac{x^2 + y^2}{2}\right)$ is the Gaussian envelope [S1, unofficial].
        The normalized Hermite polynomials are:
        $$ \bar{H}_n(z) = \frac{1}{\sqrt{2^n n!}} H_n(z) $$
        with $H_0(z) = 1$, $H_1(z) = 2z$, and $H_n(z) = 2z H_{n-1}(z) - 2(n-1) H_{n-2}(z)$ for $n > 1$ [S1, unofficial].
        The final pixel color is the sum of contributions:
        $$ \mathbf{C}(u, v) = \sum_{k=1}^K \mathcal{B}_k(x'_k, y'_k) $$

**Parameters:**
*   $N, M$: Maximum degrees of Gaussian-Hermite modes in x and y directions. Typical value: $N = M = 3$ [S1, unofficial].
*   $u$: Upsampling factor. Tested values: $\{1, 2, 4\}$ [S1, unofficial].
*   $d_{max}$: Bounding box fraction for culling. Not given in the sources.
*   $\lambda_{sparse}$: Sparsity loss weight. Typical value: $0.0005$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** Higher-order Hermite polynomials $H_n(z)$ grow rapidly. Using normalized Hermite polynomials $\bar{H}_n(z)$ removes the dominant degree-dependent growth [S1, unofficial].
*   **Aliasing:** Training strictly on scales $s \in U(1, 4)$ fails to suppress oscillations in smooth regions at higher scales. This is mitigated by fine-tuning on $s \in U(1, 8)$ or applying sparsity loss [S1, unofficial].
*   **Color Clipping:** Hard clipping during additive blending is avoided; end-to-end L1 supervision bounds the final rendering within $[0, 1]$ [S1, unofficial].

## Subtopics

### Adaptive Mode Culling
A rasterization optimization that skips the evaluation of Hermite basis functions and color accumulation for Branes whose high-order mode coefficients are negligible, thereby reducing computational load without affecting visual quality [S1, unofficial]. It checks if the magnitude of RGB coefficients for a specific mode $(n, m)$ is less than $10^{-4}$; if true, the mode is skipped [S1, unofficial]. This exploits sparsity induced by fine-tuning or sparsity loss, where unneeded coefficients are driven to zero [S1, unofficial].

### Sparsity Loss (Resonant Brane Splatting)
An explicit regularization term added to the training objective to enforce sparsity in the Hermite mode coefficients, preventing excessive vibration (aliasing) in smooth regions [S1, unofficial]. The loss is computed as:
$$ L_{sparse} = \lambda_{sparse} \cdot \frac{1}{K} \cdot \sum_{k=1}^{K} \sum_{n+m>0} ||\mathbf{c}_{n,m,k}||_1 $$
where $\lambda_{sparse}$ is the weight, $K$ is the number of channels (RGB), and $\mathbf{c}_{n,m,k}$ are the Hermite coefficients [S1, unofficial]. An aggressive value of $0.1$ stifles details, while $0.0005$ yields results virtually identical to fine-tuning [S1, unofficial].

### Resonant Brane Splatting Regularization via Fine-Tuning
A training strategy to mitigate aliasing artifacts in smooth regions at large scales by fine-tuning the model on a wider range of scales, allowing it to naturally dampen high-order coefficients [S1, unofficial]. The model learns to dampen coefficients $\mathbf{c}_{n,m}$ to 0 for $n+m > 0$ in flat/smooth areas [S1, unofficial]. Training strictly on scales $s \in U(1, 4)$ fails to suppress oscillations when generalizing to smooth regions at higher scales, causing aliasing artifacts due to over-expressing modes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Naive evaluation requires $O(K H_{SR} W_{SR})$ operations [S1, unofficial]. Optimized via a CUDA rasterizer with a dual culling strategy (bounding box and quantum turning point); Rmax culling alone accelerates rendering up to 65% without quality loss [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** RBS improves reconstruction quality over implicit and GS baselines, while achieving superior speed-quality trade-off than prior GS methods [S1, unofficial].
*   **Strengths:** Models high frequencies internally, reducing overlap and rasterization bottlenecks compared to standard Gaussians [S1, unofficial].
*   **Limitations:** Predicting excessive modes (e.g., $N=M=7$) in a single pass hampers generalization and causes smooth-region artifacts [S1, unofficial].

## Background
Resonant Brane Splatting (RBS) was introduced as a feedforward Arbitrary-Scale Super-Resolution (ASR) framework [S1, unofficial]. It builds on the expressive Gaussian-Hermite primitive but differs in appearance representation from 2DGH [54] [S1, unofficial]. It is used in ASR tasks, compared against leading implicit and explicit ASR methods [S1, unofficial].

## Sources
[S1] Resonant Brane Splatting for Arbitrary-Scale Super-Resolution, https://doi.org/10.48550/arXiv.2606.29453, fetched 2026-10-30 (unofficial)
