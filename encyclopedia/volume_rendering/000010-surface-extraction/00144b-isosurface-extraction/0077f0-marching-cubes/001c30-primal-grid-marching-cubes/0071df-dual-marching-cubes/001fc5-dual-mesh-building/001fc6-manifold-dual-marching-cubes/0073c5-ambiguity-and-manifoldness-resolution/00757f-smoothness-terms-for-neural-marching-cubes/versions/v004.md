# Smoothness Terms for Neural Marching Cubes

Also called: Regularization terms for NMC surface smoothness

## Overview
Smoothness terms for Neural Marching Cubes (NMC) are a family of loss functions ($L_{smooth}$) used to regularize generated surfaces, resolving ambiguities in shapes represented by binary voxels and preventing geometric artifacts [S1]. The family is distinguished by its use of edge gradient comparisons between the predicted mesh and ground truth, with $L_{smooth}^{(5)}$ adopted as the standard due to superior visual and quantitative performance [S1].

## Shared principles
All terms operate on a predicted mesh $F_s$ and a ground truth mesh $H_s$ for a sample $s$ from the training set $\mathcal{S}$ [S1]. Let $E_s$ be the set of edges in the mesh for sample $s$ [S1]. For an edge connecting vertices $u$ and $v$, the edge vector on the predicted mesh is $F_s^{uv} = F_s^v - F_s^u$, and on the ground truth mesh is $H_s^{uv} = H_s^v - H_s^u$ [S1]. The notation $[F_s^u]_x$ denotes the $x$-coordinate of vertex $F_s^u$, and $[F_s^{uv}]_{yz} = \sqrt{[F_s^{uv}]_y^2 + [F_s^{uv}]_z^2}$ represents the magnitude of the edge vector in the $yz$-plane [S1]. The general form of the smoothness loss is an expectation over the training set:
$$ L_{smooth} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} \text{Term}(F_s^{uv}, H_s^{uv}) $$
where $\text{Term}$ varies by specific variant [S1]. The parameters $\theta$ define the specific smoothness term variant being used (e.g., Eq. 8–12) [S1].

## Subtopics

### No Smoothness Term ($L_{smooth}^{(1)}$)
Sets the loss to zero, serving as a baseline to demonstrate the necessity of regularization [S1]. Formula: $L_{smooth}^{(1)} = 0$ [S1].

### Gradient Difference ($L_{smooth}^{(2)}$)
Minimizes the Euclidean distance between edge gradients of the predicted and ground truth meshes [S1]. Formula: $L_{smooth}^{(2)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} \| F_s^{uv} - H_s^{uv} \|_2^2$ [S1].

### Angle Preservation ($L_{smooth}^{(3)}$)
Attempts to preserve absolute angles of edges by minimizing the squared error of cross-product-like terms between coordinate components [S1]. Formula: $L_{smooth}^{(3)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} (L_y^x + L_z^x + L_x^y + L_z^y + L_x^z + L_y^z)$, where $L_y^x = ( [H_s^{uv}]_x \cdot [F_s^{uv}]_y - [F_s^{uv}]_x \cdot [H_s^{uv}]_y )^2$ [S1].

### Angle Preservation Variant ($L_{smooth}^{(4)}$)
A variant of Eq. (10) using plane magnitudes [S1]. Formula: $L_{smooth}^{(4)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} (L_{yz}^x + L_{xz}^y + L_{xy}^z)$, where $L_{yz}^x = ( [H_s^{uv}]_x \cdot [F_s^{uv}]_{yz} - [F_s^{uv}]_x \cdot [H_s^{uv}]_{yz} )^2$ [S1].

### Adaptive Gradient Regularization ($L_{smooth}^{(5)}$)
The adopted term, equivalent to Eq. (7) in Section 3.5 of the source [S1]. It applies a mask based on the length of the predicted edge vector [S1]. Formula: $L_{smooth}^{(5)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} \| \mathbb{1}(|F_s^{uv}| < \sigma) \cdot H_s^{uv} \|_2^2$ [S1]. Adopted with $\gamma = 10$ and $\sigma = 0.0002$ [S1].

## Background
The smoothness terms originate from the Neural Marching Cubes method [S1]. The specific comparison of these terms was detailed in the paper "Neural Marching Cubes" presented at SIGGRAPH 2021 (DOI: 10.1145/3478513.3480518) [S1]. The authors experimented with various regularization strategies to handle the considerable ambiguities inherent in shapes represented by binary voxels, ultimately selecting $L_{smooth}^{(5)}$ based on visual results and quantitative performance on the ABC test set at $64^3$ resolution [S1].

## Sources
[S1] Neural marching cubes, https://doi.org/10.1145/3478513.3480518, fetched 2026-10-26
