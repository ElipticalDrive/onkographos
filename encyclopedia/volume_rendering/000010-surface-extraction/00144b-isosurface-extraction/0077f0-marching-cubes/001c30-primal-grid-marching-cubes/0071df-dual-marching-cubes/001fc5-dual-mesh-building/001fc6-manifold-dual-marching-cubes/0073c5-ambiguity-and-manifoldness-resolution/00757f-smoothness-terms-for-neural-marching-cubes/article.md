# Smoothness Terms for Neural Marching Cubes

Also called: Regularization terms for NMC surface smoothness

## Overview
Smoothness Terms for Neural Marching Cubes (NMC) are a family of loss functions ($L_{smooth}$) used to regularize generated surfaces to resolve topological ambiguities in shapes represented by binary voxels and prevent geometric artifacts [S1]. It builds on [Ambiguity and Manifoldness Resolution](22850-ambiguity-and-manifoldness-resolution.md) and differs from [Geometric Self-Intersection Elimination](4757-geometric-self-intersection-elimination.md) and [Dual Nodes Generation with Connectivity Inversion](7685-dual-nodes-generation-with-connectivity-inversion.md) by operating through edge-based regularization terms computed over the predicted mesh rather than modifying dual mesh connectivity or triangulation geometry at inference time [S1]. The family is distinguished by its use of edge gradient constraints, with the final adopted term ($L_{smooth}^{(5)}$) selected based on visual results and quantitative performance [S1].

## Shared principles
All methods in this family share the objective of minimizing surface irregularities by comparing the geometry of the predicted mesh against a reference at the level of mesh edges [S1]. The core mechanism involves defining an edge $(u, v)$ connecting two vertices $u$ and $v$ on the predicted mesh surface $\mathcal{S}$ [S1]. Let $F_s^u$ and $F_s^v$ be the 3D coordinates of vertices $u$ and $v$ on the predicted mesh for sample $s$, and let $H_s^u$ and $H_s^v$ be the corresponding coordinates on the ground truth mesh or a target structure [S1]. The predicted edge vector is $F_s^{uv} = F_s^v - F_s^u$, and the target edge vector is $H_s^{uv} = H_s^v - H_s^u$ [S1]. The smoothness loss is computed as an expectation over a set of samples $\mathcal{S}$, summing a penalty term over all edges $(u, v) \in E_s$ in the predicted mesh [S1]. The terms rely on coordinate-wise components, where $[V]_x$, $[V]_y$, and $[V]_z$ denote the x, y, and z components of a vector $V$, and a derived component for 2D projection is defined as $[V]_{yz} = \sqrt{[V]_y^2 + [V]_z^2}$ [S1].

## Subtopics

### No Smoothness Term ($L_{smooth}^{(1)}$)
This variant applies no regularization and serves as a baseline to demonstrate the necessity of smoothness terms in resolving voxel-based ambiguities [S1].
$$ L_{smooth}^{(1)} = 0 $$

### Gradient Difference Term ($L_{smooth}^{(2)}$)
This term minimizes the Euclidean distance between the edge gradients of the predicted mesh and the ground truth, encouraging predicted edges to align in direction and magnitude with target edges [S1].
$$ L_{smooth}^{(2)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} \| F_s^{uv} - H_s^{uv} \|_2^2 $$

### Absolute Angle Preservation Terms ($L_{smooth}^{(3)}$ and $L_{smooth}^{(4)}$)
These terms aim to preserve the absolute angles of edges relative to the coordinate axes, based on the principle that in an ideal smooth surface, the ratio of coordinate components of an edge vector should be preserved between the prediction and the target [S1]. For example, $[H^{uv}]_x / |[H^{uv}]_y| = [F^{uv}]_x / |[F^{uv}]_y|$, which implies $[H^{uv}]_x \cdot |[F^{uv}]_y| - [F^{uv}]_x \cdot |[H^{uv}]_y| = 0$ [S1].
$$ L_{smooth}^{(3)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} (L_y^x + L_z^x + L_x^y + L_z^y + L_x^z + L_y^z) $$
where
$$ L_y^x = ( [H_s^{uv}]_x \cdot [F_s^{uv}]_y - [F_s^{uv}]_x \cdot [H_s^{uv}]_y )^2 $$
$$ L_{smooth}^{(4)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} (L_{yz}^x + L_{xz}^y + L_{xy}^z) $$
where
$$ L_{yz}^x = ( [H_s^{uv}]_x \cdot [F_s^{uv}]_{yz} - [F_s^{uv}]_x \cdot [H_s^{uv}]_{yz} )^2 $$
and $[F_s^{uv}]_{yz} = \sqrt{[F_s^{uv}]_y^2 + [F_s^{uv}]_z^2}$ [S1].

### Short Edge Suppression Term ($L_{smooth}^{(5)}$)
This is the term adopted in the final Neural Marching Cubes implementation, equivalent to the smoothness term described in Section 3.5 of the source work [S1]. It penalizes the target edge vector $H_s^{uv}$ only when the length of the predicted edge $F_s^{uv}$ is below a threshold $\sigma$ [S1].
$$ L_{smooth}^{(5)} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} \| \mathbb{1}(|F_s^{uv}| < \sigma) \cdot H_s^{uv} \|_2^2 $$
Here, $\mathbb{1}(\cdot)$ is the indicator function, and $|F_s^{uv}|$ denotes the Euclidean length $\| F_s^{uv} \|_2$ [S1]. The source specifies the adoption of this term based on visual results and quantitative performance, using parameters $\gamma = 10$ and $\sigma = 0.0002$ [S1].

## Background
The concept of using smoothness terms to regularize surfaces derived from voxel data originates from the challenges of representing continuous shapes from discrete binary inputs [S1]. The specific family of terms for Neural Marching Cubes was introduced to address these ambiguities directly within the neural field optimization framework [S1]. The comparison of these terms was conducted on the ABC test set with binary voxel input at $64^3$ resolution [S1].

## Sources
[S1] Neural marching cubes, https://doi.org/10.1145/3478513.3480518, fetched 2026-10-26
