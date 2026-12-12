# Neural SDF Inference via Gaussian Pulling

Also called: Center Loss, Disk Loss, Disk Loss / Center Loss, Neural Signed Distance Function Inference through Splatting 3D Gaussians Pulled on Zero-Level Set, Neural-Pull, Pulling to Centers, Pulling to Disks

## Overview
Neural SDF Inference via Gaussian Pulling is a method for inferring a neural Signed Distance Function (SDF) from multi-view RGB images by dynamically aligning 3D Gaussians to the SDF's zero-level set using a differentiable 'pulling' operation [S1]. It solves the problem of inferring continuous geometry from the discrete, sparse, and off-surface drifting 3D Gaussians used in 3D Gaussian Splatting (3DGS) [S1]. Unlike its siblings [17501-3d-gaussian-splatting-for-surface-reconstruction.md] and [20857-gsurf.md], which often rely on volume rendering branches or monocular priors, this method seamlessly merges 3DGS with neural SDF learning by using multi-view consistency to constrain surface inference through explicit geometric alignment [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Posed multi-view RGB images $\{v_i\}_{i=1}^I$ and an initial set of 3D Gaussians $\{g_j\}_{j=1}^J$ with attributes (mean $\mu_j$, covariance $\Sigma_j$, opacity $\alpha_j$, color $c_j$) [S1].
*   **Outputs:** Optimized Gaussian attributes, a neural SDF network $f$, and a mesh extracted via Marching Cubes [S1].

**Data Structures:**
*   **3D Gaussian $g_j$:** Defined by mean $\mu_j \in \mathbb{R}^3$, covariance matrix $\Sigma_j \in \mathbb{R}^{3 \times 3}$ (derived from variances $r_1, r_2, r_3$ and rotation), opacity $\alpha_j \in [0,1]$, and color $c_j \in \mathbb{R}^3$ [S1].
*   **Neural SDF $f$:** An MLP with 8 layers, 256 hidden units, and ReLU activation, initialized as a sphere [S1]. It maps a query point $q \in \mathbb{R}^3$ to a signed distance $s = f(q)$ [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize the SDF network $f$ as a sphere. Initialize 3D Gaussians $\{g_j\}$ using standard 3DGS densification strategies, with modifications: newly cloned Gaussians are initialized around original Gaussians (not at the same position), and larger Gaussians are split more frequently to avoid underfitting [S1].
2.  **Gaussian Rendering:** Render the learnable Gaussians $\{g_j\}$ into RGB images using the volume rendering equation [S1]:
    $$ C'(u, v) = \sum_{j=1}^{J} c_j \cdot \alpha_j \cdot p_j(u, v) \prod_{k=1}^{j-1} (1 - \alpha_k \cdot p_k(u, v)) $$
    where $C'(u, v)$ is the rendered color at pixel $(u, v)$, and $p_j(u, v)$ is the 2D projection probability of the $j$-th Gaussian [S1]. At a 3D query point $q$, the probability is:
    $$ p_j(q) = \exp\left(-0.5 \cdot (q - \mu_j)^T \Sigma_j^{-1} (q - \mu_j)\right) $$
    where $\mu_j$ is the center and $\Sigma_j$ is the covariance matrix [S1].
3.  **Neural Pulling (Aligning Gaussians):** Dynamically align each Gaussian $g_j$ onto the zero-level set of the neural SDF $f$ [S1].
    *   Calculate the signed distance at the Gaussian center: $s_j = f(\mu_j)$ [S1].
    *   Calculate the gradient (surface normal) at the center: $\nabla f(\mu_j)$ [S1].
    *   Update the center to $\mu'_j$ on the zero-level set:
        $$ \mu'_j = \mu_j - s_j \cdot \frac{\nabla f(\mu_j)}{|\nabla f(\mu_j)|} $$
    *   The pulled Gaussian $g'_j$ shares the same attributes ($c_j, \alpha_j, \Sigma_j$) as $g_j$ but has the new center $\mu'_j$ [S1].
4.  **SDF Inference via Pulling Queries:** Update the neural SDF by pulling neighboring query points onto the disks defined by the pulled Gaussians $\{g'_j\}$ [S1].
    *   For a query point $q$, calculate its signed distance $s = f(q)$ and gradient $\nabla f(q)$ [S1].
    *   Pull $q$ to the zero-level set:
        $$ q' = q - s \cdot \frac{\nabla f(q)}{|\nabla f(q)|} $$
    *   Identify the nearest pulled Gaussian $\bar{g}$ (with center $\bar{\mu}$) based on distance $||\mu'_j - q||^2_2$ [S1].
    *   Maximize the probability of $q'$ belonging to $\bar{g}$ by minimizing the negative logarithm of:
        $$ L_{Pull}(q'; \bar{\mu}) = \exp\left(-\frac{1}{2} \cdot (q' - \bar{\mu})^T \bar{\Sigma}^{-1} (q' - \bar{\mu})\right) $$
        where $\bar{\Sigma}$ is the covariance of $\bar{g}$ [S1].
5.  **Geometric Constraints:** Apply additional constraints to regularize the SDF and Gaussians [S1]:
    *   **Thin Disk Constraint ($L_{Thin}$):** Encourage Gaussians to become thin disks by penalizing the minimum variance among the three axes ($r_1, r_2, r_3$):
        $$ L_{Thin} = ||\min\{r_1, r_2, r_3\}||_1 $$
        The axis with minimum variance $\bar{r} = \min\{r_1, r_2, r_3\}$ defines the Gaussian normal $n_j$ [S1].
    *   **Tangency Constraint ($L_{Tangent}$):** Align the Gaussian normal $n_j$ with the SDF gradient at the pulled center $\mu'_j$:
        $$ L_{Tangent} = 1 - \frac{\nabla f(\mu'_j)}{|\nabla f(\mu'_j)|} \cdot n_j $$
    *   **Orthogonal Pulling Constraint ($L_{Orthogonal}$):** Ensure the pulling path follows the shortest distance (orthogonal to the disk) by aligning the SDF gradient at query $q$ with the normal $\bar{n}$ of the nearest pulled Gaussian disk $\bar{g}$:
        $$ L_{Orthogonal} = 1 - \frac{\nabla f(q)}{|\nabla f(q)|} \cdot \bar{n} $$
6.  **Rendering Pulled Gaussians:** Render the aligned Gaussians $\{g'_j\}$ into images $\{v'_i\}$ using splatting [S1].
7.  **Optimization:** Jointly optimize $\{g_j\}$ and $f$ by minimizing the total objective [S1]:
    $$ \min_{\{g_j\}, f} L_{Splatting} + \alpha L_{Thin} + \beta L_{Tangent} + \gamma L_{Pull} + \delta L_{Orthogonal} $$
    where $L_{Splatting} = 0.8 \cdot L_1(v'_i, v_i) + 0.2 \cdot L_{D-SSIM}(v'_i, v_i)$ [S1].
8.  **Surface Extraction:** Extract the mesh using the Marching Cubes algorithm on the optimized SDF $f$. For small scenes, use resolution 800. For large scenes, split into parts and reconstruct each with resolution 800 [S1].

**Parameters:**
*   Regularization weights: $\alpha=100$ (Thin), $\beta=0.1$ (Tangent), $\gamma=1$ (Pull), $\delta=0.1$ (Orthogonal) [S1].
*   Optimization iterations: 15k total. Densification stops and pulling/constraints are incorporated at 7k iterations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NeuralSDFPulling:
    def __init__(self, gaussians, sdf_net, num_iterations=15000, densify_stop=7000):
        """
        gaussians: List of Gaussian objects with attributes:
                   - mu: (J, 3) mean positions
                   - cov: (J, 3, 3) covariance matrices
                   - alpha: (J,) opacities
                   - color: (J, 3) colors
        sdf_net: Neural network instance with forward(q) -> s, grad(q) -> grad
        """
        self.gaussians = gaussians
        self.sdf_net = sdf_net
        self.num_iterations = num_iterations
        self.densify_stop = densify_stop
        
        # Hyperparameters
        self.alpha = 100.0  # L_Thin weight
        self.beta = 0.1     # L_Tangent weight
        self.gamma = 1.0    # L_Pull weight
        self.delta = 0.1    # L_Orthogonal weight
        
        # Optimizers
        self.optimizer_gaussians = torch.optim.Adam(gaussians.parameters(), lr=1e-4)
        self.optimizer_sdf = torch.optim.Adam(sdf_net.parameters(), lr=1e-3)

    def get_gaussian_normal(self, gaussian):
        """
        Returns the normal vector of a Gaussian, defined by the axis with minimum variance.
        gaussian.cov is (3, 3). We find the eigenvector corresponding to the smallest eigenvalue.
        """
        # Eigendecomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(gaussian.cov)
        # eigenvalues are sorted ascending. Smallest variance is eigenvalues[0]
        # The corresponding normal is eigenvectors[:, 0]
        return eigenvectors[:, 0]

    def pull_gaussian(self, gaussian):
        """
        Pulls a single Gaussian onto the SDF zero-level set.
        Returns the pulled Gaussian (with updated mean).
        """
        mu = gaussian.mu
        s = self.sdf_net.forward(mu) # Signed distance
        grad = self.sdf_net.gradient(mu) # Gradient of SDF at mu
        
        # Normalize gradient
        grad_norm = torch.norm(grad, dim=-1, keepdim=True)
        grad_normalized = grad / grad_norm
        
        # Update center: mu' = mu - s * grad_normalized
        mu_pulled = mu - s * grad_normalized
        
        # Create pulled Gaussian (copy attributes, update mean)
        pulled_gaussian = Gaussian(
            mu=mu_pulled,
            cov=gaussian.cov,
            alpha=gaussian.alpha,
            color=gaussian.color
        )
        return pulled_gaussian

    def pull_query(self, q, sdf_net):
        """
        Pulls a query point q onto the SDF zero-level set.
        """
        s = sdf_net.forward(q)
        grad = sdf_net.gradient(q)
        grad_norm = torch.norm(grad, dim=-1, keepdim=True)
        grad_normalized = grad / grad_norm
        q_pulled = q - s * grad_normalized
        return q_pulled

    def compute_losses(self, pulled_gaussians, query_points, gt_images, rendered_images):
        """
        Computes the total loss for the current iteration.
        """
        losses = {}
        
        # 1. Rendering Loss (L_Splatting)
        # Assuming render function returns L1 and D-SSIM components
        l1_loss = F.l1_loss(rendered_images, gt_images)
        d_ssim_loss = 1.0 - self.compute_dssim(rendered_images, gt_images) # Placeholder for D-SSIM
        losses['L_Splatting'] = 0.8 * l1_loss + 0.2 * d_ssim_loss
        
        # 2. Thin Disk Loss (L_Thin)
        # min(r1, r2, r3) for each Gaussian
        eigenvalues = torch.linalg.eigvalsh(pulled_gaussians.cov) # (J, 3)
        min_var = torch.min(eigenvalues, dim=1)[0] # (J,)
        losses['L_Thin'] = torch.mean(torch.abs(min_var))
        
        # 3. Tangency Loss (L_Tangent)
        # Align Gaussian normal with SDF gradient at pulled center
        tangent_loss_sum = 0.0
        for g_pulled in pulled_gaussians:
            mu_pulled = g_pulled.mu
            grad_at_pulled = self.sdf_net.gradient(mu_pulled)
            grad_norm = torch.norm(grad_at_pulled)
            grad_normalized = grad_at_pulled / grad_norm
            
            # Get Gaussian normal from its covariance (axis of min variance)
            # Note: In practice, use the original Gaussian's cov or pulled's (they are same)
            g_normal = self.get_gaussian_normal(g_pulled)
            
            # Dot product
            dot_prod = torch.dot(grad_normalized, g_normal)
            tangent_loss_sum += (1.0 - dot_prod)
        losses['L_Tangent'] = tangent_loss_sum / len(pulled_gaussians)
        
        # 4. Pulling Probability Loss (L_Pull)
        # For each query point, pull it, find nearest pulled Gaussian, maximize prob
        pull_loss_sum = 0.0
        for q in query_points:
            q_pulled = self.pull_query(q, self.sdf_net)
            
            # Find nearest pulled Gaussian center
            centers = torch.stack([g.mu for g in pulled_gaussians]) # (J, 3)
            dists = torch.norm(centers - q, dim=1) # (J,)
            nearest_idx = torch.argmin(dists)
            nearest_g = pulled_gaussians[nearest_idx]
            
            # Compute probability: exp(-0.5 * (q_pulled - mu)^T Sigma^-1 (q_pulled - mu))
            diff = q_pulled - nearest_g.mu
            # Use pseudo-inverse for stability if needed, but Sigma is positive definite
            cov_inv = torch.inverse(nearest_g.cov)
            exponent = -0.5 * torch.dot(diff, torch.matmul(cov_inv, diff))
            prob = torch.exp(exponent)
            
            # Minimize negative log probability
            pull_loss_sum += -torch.log(prob + 1e-8)
        losses['L_Pull'] = pull_loss_sum / len(query_points)
        
        # 5. Orthogonal Pulling Loss (L_Orthogonal)
        # Align SDF gradient at q with normal of nearest pulled Gaussian
        orthogonal_loss_sum = 0.0
        for q in query_points:
            grad_q = self.sdf_net.gradient(q)
            grad_norm_q = torch.norm(grad_q)
            grad_normalized_q = grad_q / grad_norm_q
            
            # Find nearest pulled Gaussian
            centers = torch.stack([g.mu for g in pulled_gaussians])
            dists = torch.norm(centers - q, dim=1)
            nearest_idx = torch.argmin(dists)
            nearest_g = pulled_gaussians[nearest_idx]
            
            # Get normal of nearest pulled Gaussian
            n_bar = self.get_gaussian_normal(nearest_g)
            
            dot_prod = torch.dot(grad_normalized_q, n_bar)
            orthogonal_loss_sum += (1.0 - dot_prod)
        losses['L_Orthogonal'] = orthogonal_loss_sum / len(query_points)
        
        return losses

    def step(self, iteration, gt_images, query_points):
        """
        Performs one optimization step.
        """
        self.optimizer_gaussians.zero_grad()
        self.optimizer_sdf.zero_grad()
        
        # 1. Pull Gaussians
        pulled_gaussians = [self.pull_gaussian(g) for g in self.gaussians]
        
        # 2. Render Pulled Gaussians
        rendered_images = self.render(pulled_gaussians) # Placeholder for rasterization
        
        # 3. Compute Losses
        losses = self.compute_losses(pulled_gaussians, query_points, gt_images, rendered_images)
        
        # 4. Backward Pass
        total_loss = (losses['L_Splatting'] + 
                      self.alpha * losses['L_Thin'] + 
                      self.beta * losses['L_Tangent'] + 
                      self.gamma * losses['L_Pull'] + 
                      self.delta * losses['L_Orthogonal'])
        
        total_loss.backward()
        
        self.optimizer_gaussians.step()
        self.optimizer_sdf.step()
        
        # 5. Densification Logic (Simplified)
        if iteration < self.densify_stop:
            self.densify_gaussians()
        else:
            # Stop densification, just optimize
            pass
            
        return total_loss.item()

    def extract_mesh(self, resolution=800):
        """
        Extracts mesh using Marching Cubes on the SDF.
        """
        # Generate grid points
        # Run Marching Cubes on SDF values at grid points
        # Return mesh
        pass
```

**Edge Cases and Pitfalls:**
*   **Discreteness and Sparseness:** 3D Gaussians are discrete and may be sparsely distributed, making SDF inference difficult [S1]. The "Pulling to Disks" approach is chosen over "Pulling to Centers" because the latter causes the loss gradient to remain constant as the query approaches the center, leading the SDF to overfit to every Gaussian center. Pulling to disks provides higher tolerance for off-center queries, enabling continuous field learning [S1].
*   **Off-surface Drift:** Gaussians may drift off the surface. The pulling operation corrects this by aligning them to the zero-level set [S1].
*   **Large Scenes:** For large scenes, the SDF reconstruction must be split into parts to bypass computational resource limitations, each reconstructed with resolution 800 [S1].

## Subtopics

### Volume Rendering with Surface Patch Sensing
A variant that infers SDFs from multi-view images via volume rendering by defining a local patch around the estimated ray-surface intersection using the SDF [S2]. It samples points around the patch using a Gaussian distribution, applies mask and weight filtering, and pulls points to the zero-level set using gradients and SDF [S2]. It computes depth, photometric, and surface fitting losses on pulled points [S2]. This method outperforms NeuralRGBD, MonoSDF, DROID-SLAM, NICER-SLAM, and NICE-SLAM across ScanNet, Replica, and Tanks and Temples benchmarks, especially on planar structures [S2]. It is evaluated on ScanNet (using ground truth depth maps), Replica (using monocular cues from pretrained Omnidata model), and Tanks and Temples (following MonoSDF setup) [S2].

## Operating characteristics
*   **Time Complexity:** The method requires joint optimization of Gaussians and SDF. Training time on DTU is 21.8 minutes, comparable to 2DGS (20.5 minutes) but significantly faster than NeuS (~12 hours) [S1]. On Tanks and Temples, it takes 37.6 minutes compared to NeuS's ~12 hours [S1].
*   **Memory Complexity:** Depends on the number of Gaussians and the resolution of the SDF grid for Marching Cubes. Large scenes require splitting into parts to manage memory [S1].
*   **Measured Performance:** On DTU, it achieves a mean Chamfer Distance of 0.52, outperforming 2DGS (0.54) and GSurfels (0.56) [S1]. On Tanks and Temples, it achieves a mean F-score of 0.84, surpassing NeuS (0.54) [S1].
*   **Strengths:** Recovers accurate, smooth, and complete surfaces with more geometry details by leveraging multi-view consistency and explicit geometric constraints [S1]. Avoids artifacts like large sky spheres common in TSDF or screened Poisson fusion [S1].
*   **Limitations:** Performance depends on the quality of the initial 3D Gaussians. Sparsity and non-uniform distribution of Gaussians can still pose challenges, though mitigated by the disk-pulling strategy [S1].
*   **When to Use:** Suitable for multi-view surface reconstruction where high-quality rendering and accurate geometry are required, and computational resources allow for joint optimization of Gaussians and SDF.
*   **When Not to Use:** Not suitable for single-view reconstruction without additional priors, or for scenes with extremely sparse multi-view coverage where Gaussian initialization is poor.

## Background
The method was proposed in "Neural Signed Distance Function Inference through Splatting 3D Gaussians Pulled on Zero-Level Set" [S1]. It builds upon 3D Gaussian Splatting (3DGS) [30] and Neural-Pull [45], aiming to bridge the gap between discrete Gaussian primitives and continuous implicit representations. The key innovation is the use of differentiable pulling to align Gaussians with the SDF zero-level set and to pull query points onto Gaussian disks, enabling robust surface reconstruction from sparse and non-uniformly distributed Gaussians [S1]. The thin disk constraint and tangency/orthogonal pulling constraints were introduced to enforce geometric consistency [S1].

## Sources
[S1] Neural Signed Distance Function Inference through Splatting 3D Gaussians Pulled on Zero-Level Set, https://doi.org/10.48550/arXiv.2410.14189, fetched 2026-10-29
[S2] Sensing Surface Patches in Volume Rendering for Inferring Signed Distance Functions, https://doi.org/10.1609/aaai.v39i4.32426, fetched 2026-10-26
