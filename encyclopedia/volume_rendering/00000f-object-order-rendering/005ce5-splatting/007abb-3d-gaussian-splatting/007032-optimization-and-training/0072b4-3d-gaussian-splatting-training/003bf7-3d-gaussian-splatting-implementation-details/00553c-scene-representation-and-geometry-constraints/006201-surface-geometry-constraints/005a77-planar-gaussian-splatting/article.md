# Planar Gaussian Splatting

Also called: PGS, PGSR, Planar GS

## Overview
Planar Gaussian Splatting (PGS) is an unsupervised neural rendering framework that reconstructs 3D geometry and explicitly parses 3D planar surfaces from multiple RGB images without requiring 3D plane labels or depth supervision [S1]. It extends 3D Gaussian Splatting by introducing discriminative plane descriptors and a hierarchical Gaussian Mixture Tree (GMT) to group Gaussian primitives into distinct planar instances [S1]. Unlike vanilla 3D Gaussian Splatting, which produces floating ellipsoids, PGS enforces local planar alignment and uses 2D segmentation priors from foundation models (e.g., SAM) to ensure Gaussians lie on object surfaces and are grouped by planarity [S1].

## How it works
**Inputs:** A set of multiple RGB images of a scene [S1].
**Outputs:** A set of 3D Gaussian primitives with optimized parameters (position, covariance, color, opacity, spherical harmonics, surface normal, and plane descriptor) and a hierarchical tree structure grouping these primitives into 3D planes [S1].

**Data Structures:**
1.  **Gaussian Primitive:** Contains standard 3DGS parameters plus:
    *   $\mathbf{n} \in \mathbb{R}^3$: Surface normal vector at the center [S1].
    *   $\mathbf{z} \in \mathbb{R}^d$: Learnable plane descriptor vector with unit norm ($\|\mathbf{z}\|_2 = 1$) [S1].
2.  **Gaussian Mixture Tree (GMT):** A tree-structured arrangement where leaf nodes correspond to distinct 3D planes. Parent nodes are formed by probabilistically merging child nodes [S1].
3.  **Region Adjacency Graph (RAG):** Used to merge 2D segments belonging to the same planar surface. Nodes represent segments; edges connect adjacent segments if planar distance < 10 cm and surface normal cosine distance < 20 degrees [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Initialize Gaussian locations and colors using a sparse point cloud obtained from Structure-from-Motion (SfM) on training images [S1].
    *   Initialize plane descriptors $\mathbf{z}$ and normals $\mathbf{n}$ [S1].

2.  **Plane Descriptor Learning via 2D SAM Lifting:**
    *   Prompt Segment Anything Model (SAM) with a $32 \times 32$ regular grid of points on each input image to generate masks [S1].
    *   Ignore segments with high variance in normal vectors as invalid [S1].
    *   Render a 2D descriptor image by blending the 3D descriptors $\mathbf{z}$ of the Gaussian field for the current camera view [S1].
    *   Solve for linear regression weights $\hat{\mathbf{W}}$ to map rendered descriptors to 2D segment labels:
        $$ \hat{\mathbf{W}} = (\mathbf{Z}^T \mathbf{Z})^{-1} \mathbf{Z}^T \mathbf{Y} $$
        where $\mathbf{Z} \in \mathbb{R}^{P \times (d+1)}$ is the matrix of rendered 3D descriptors augmented with a column of 1s, and $\mathbf{Y} \in \mathbb{R}^{P \times m}$ is the matrix of one-hot labels for segments ($m$ varies per image) [S1].
    *   Compute segmentation loss:
        $$ \mathcal{L}_{seg} = \sum_i \| \mathbf{y}_i - \hat{\mathbf{y}}_i \|_1 $$
        where $\hat{\mathbf{y}}_i = [\mathbf{z}_i | 1] \cdot \hat{\mathbf{W}}$ and $\mathbf{y}_i$ is the one-hot label vector for segment $i$ [S1].
    *   Merge segments using a Region Adjacency Graph (RAG) with thresholds: planar distance < 10 cm and surface normal cosine distance < 20 degrees [S1].

3.  **Gaussian Mixture Tree (GMT) Construction:**
    *   Lift boundary points of each refined SAM mask proposal into 3D space using the rendered depth map and camera parameters [S1].
    *   Compute the mean and covariance matrix of a Gaussian distribution for each set of boundary 3D points from all training images collectively [S1].
    *   These distributions form the leaf nodes of the GMT [S1].

4.  **Local Planar Alignment:**
    *   Compute K Nearest Neighbors (KNN) indices for each Gaussian (K=30) [S1].
    *   Recompute KNN after any refinement (cloning, splitting, culling) [S1].
    *   Compute the $3 \times 3$ covariance matrix of the KNN Gaussian centers [S1].
    *   Perform Singular Value Decomposition (SVD) on the covariance matrix [S1]. The local tangent plane is defined by the two eigenvectors corresponding to the two largest eigenvalues [S1].
    *   Project Gaussian centers onto their local tangent planes to enforce surface alignment [S1].
    *   Apply Laplacian smoothing on learned normal and descriptor features by averaging over KNN neighbors [S1].
    *   This step is applied every 500 iterations [S1].

5.  **Holistic Separability (Mean-Shift):**
    *   Apply recurrent mean-shift to enhance separability of descriptors corresponding to distinct planes [S1].
    *   Update rule:
        $$ \mathbf{Z} \leftarrow \mathbf{Z} \cdot (\eta \cdot \mathbf{K} \cdot \mathbf{D}^{-1} + (1-\eta) \cdot \mathbf{I}) $$
        where $\mathbf{Z} \in \mathbb{R}^{N \times d}$ is the matrix of descriptors, $\mathbf{K} \in \mathbb{R}^{N \times N}$ is the pairwise distance kernel using von Mises-Fisher (concentration parameter $\gamma = 60$), $\mathbf{D}$ is the diagonal matrix of row sums of $\mathbf{K}$, $\mathbf{I}$ is the identity matrix, and $\eta$ is a mixing parameter [S1].
    *   **Efficient Kernel Estimation:** Since computing full $\mathbf{K}$ is quadratic in memory, estimate $\mathbf{K}$ on a random subset of $M$ points ($M \ll N$) without replacement [S1]. Propagate and share the estimated kernel and update vectors across all KNN samples within the chosen set [S1]. Continue sampling until an update vector is computed for all samples or their neighbors [S1].
    *   Run mean-shift once after 2k iterations, then every 100 iterations [S1]. Use 10 update steps per run [S1].

6.  **Rendering and Optimization:**
    *   Optimize Gaussian parameters (including $\mathbf{z}$ and $\mathbf{n}$) through standard Gaussian Splatting rendering at leaf nodes [S1].
    *   Parent nodes are recursively formed by merging Gaussian nodes probabilistically based on the GMT structure [S1].

**Parameters:**
*   Training iterations: 15,000 [S1].
*   Gradient densification threshold: 0.001 (increased to limit cloning/splitting) [S1].
*   Spherical harmonics degrees: 2 [S1].
*   KNN neighbors (K): 30 [S1].
*   RAG cutting edge threshold: 10 cm (planar distance), 20 degrees (normal cosine distance) [S1].
*   Mean-shift frequency: Every 100 iterations (after initial 2k) [S1].
*   Mean-shift update steps: 10 [S1].
*   Mean-shift gamma ($\gamma$): 60 [S1].
*   Local planar alignment frequency: Every 500 iterations [S1].

**Edge Cases and Pitfalls:**
*   **Memory:** Computing the full kernel $\mathbf{K}$ is quadratic in memory and infeasible for millions of points. The subset estimation strategy is used to avoid quadratic memory overhead [S1].
*   **SAM Ambiguity:** SAM may return subparts, parts, or entire objects for a single point. High-variance normal segments must be ignored [S1].
*   **Variable Segments:** The linear regression is recomputed for each camera view, with target vector length $m$ varying per image based on segment count [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_pgs(images, poses):
    # 1. Initialization
    gaussians = init_from_sfm(images)  # [G] Standard SfM point cloud initialization
    gaussians.z = init_descriptors()   # [G] ||z||_2 = 1
    gaussians.n = init_normals()       # [G] Random or aligned initialization
    knn_indices = compute_knn(gaussians, k=30)

    for iteration in range(15000):
        # 2. Plane Descriptor Learning & Optimization
        for img, pose in zip(images, poses):
            masks = sam_prompt(img, grid=(32, 32))
            valid_masks = filter_high_normal_variance(masks)
            Z_rendered = render_descriptor_image(gaussians.z, pose)
            Y = one_hot_labels(valid_masks)
            Z_aug = augment_bias(Z_rendered)  # [G] Append column of 1s
            W_hat = solve_linear_regression(Z_aug, Y)  # (Z^T Z)^-1 Z^T Y
            y_pred = predict_labels(Z_rendered, W_hat)
            loss_seg = l1_loss(Y, y_pred)
            loss_seg.backward()

        # 3. GMT Construction (Leaf Nodes)
        leaf_nodes = []
        for mask in valid_masks:
            boundary_3d = lift_boundary_points(mask, rendered_depth, pose)
            mu, Sigma = compute_gaussian_distribution(boundary_3d)
            leaf_nodes.append(GaussianNode(mu, Sigma))
        gmt = build_tree(leaf_nodes)  # [G] Bottom-up probabilistic merging

        # 4. Local Planar Alignment (every 500 iters)
        if iteration % 500 == 0:
            knn_indices = compute_knn(gaussians, k=30)
            for g in gaussians:
                cov = compute_covariance(gaussians[knn_indices[g]])
                U, S, Vt = svd(cov)
                tangent_plane = Vt[:2, :]
                g.center = project_onto_plane(g.center, tangent_plane)
            smooth_normals_and_descriptors(gaussians, knn_indices)

        # 5. Holistic Separability / Mean-Shift (every 100 iters, after 2k)
        if iteration == 2000 or iteration % 100 == 0:
            Z = gaussians.z
            subset_idx = random_sample(N, M)
            K_subset = compute_vmf_kernel(Z[subset_idx], gamma=60)
            D_subset = diag(row_sums(K_subset))
            update = K_subset @ inv(D_subset) + (1 - eta) * I
            for _ in range(10):
                Z = Z @ update
            gaussians.z = normalize(Z)

        # 6. Rendering & Standard 3DGS Optimization
        render_images(gaussians, poses)
        optimize_gaussians(grad_threshold=0.001, sh_degree=2)
        knn_indices = compute_knn(gaussians, k=30)
```

## Subtopics

### Plane Descriptor Learning via 2D SAM Lifting
Learns 3D plane descriptors $\mathbf{z}$ by lifting 2D segmentation masks from SAM to 3D using linear regression [S1]. It maps rendered 3D descriptors to 2D segment labels, resolving the lack of multi-view proposal association and variable numbers of masks [S1]. The descriptor $\mathbf{z}$ is constrained to unit norm [S1]. The linear regression weights $\hat{\mathbf{W}}$ are solved analytically, and the loss is the L1 distance between predicted and one-hot labels [S1].

### Local Planar Alignment of 3DGS
Enforces that Gaussian centers lie on object surfaces by projecting them onto local tangent planes [S1]. The tangent plane is computed from the K Nearest Neighbors (KNN) covariance matrices via SVD [S1]. This step also applies Laplacian smoothing on normal and descriptor features by averaging over KNN neighbors [S1]. It is applied every 500 iterations to maintain surface fidelity [S1].

### Gaussian Mixture Tree
A probabilistic, bottom-up modeling approach for planar construction [S1]. The scene is modeled as a tree where leaf nodes are Gaussian distributions derived from SAM mask boundaries, and parent nodes are formed by merging child nodes [S1]. This structure identifies distinct 3D plane instances and groups Gaussian primitives hierarchically [S1].

## Operating characteristics
*   **Time Complexity:** The mean-shift update is optimized to take approximately one second on the GPU using subset estimation, with holistic separability applied every 100 iterations, introducing minor overhead [S1].
*   **Memory Complexity:** Standard 3DGS memory usage, plus overhead for descriptors and normals [S1]. The kernel estimation avoids $O(N^2)$ memory by using a subset $M \ll N$ [S1].
*   **Performance:** On ScanNet, PGS achieves an Accuracy of 0.137 and Completeness of 0.118, outperforming PlanarRecon (Accuracy 0.154, Completeness 0.187) [S1].
*   **Strengths:** Unsupervised (no depth/3D labels required), state-of-the-art planar reconstruction, fast optimization compared to existing optimization-based methods, generalizable to new scenes [S1].
*   **Limitations:** Relies on SAM for initial segmentation, which may fail on textureless or ambiguous regions. High-quality rendering is not the primary objective (limited to SH degree 2) [S1].
*   **Hardware:** Tested on a single NVIDIA GeForce RTX 2080 Ti [S1].

## Background
Planar Gaussian Splatting (PGS) was proposed by Farhad G. Zanjani, Hong Cai, Hanno Ackermann, Leila Mirvakhabova, and Fatih Porikli from Qualcomm AI Research [S1]. It was presented as arXiv:2412.01931v1 (Dec 2024) [S1]. The method addresses the limitation of vanilla 3D Gaussian Splatting, which produces floating ellipsoids rather than explicit surfaces, by integrating planar constraints and hierarchical grouping directly into the rendering framework [S1].

## Sources
[S1] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
