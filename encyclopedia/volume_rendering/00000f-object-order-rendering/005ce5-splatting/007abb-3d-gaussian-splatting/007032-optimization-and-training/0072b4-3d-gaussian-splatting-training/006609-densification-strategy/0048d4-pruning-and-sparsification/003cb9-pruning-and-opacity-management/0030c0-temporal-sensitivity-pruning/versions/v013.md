# Temporal Sensitivity Pruning
## Overview
Temporal Sensitivity Pruning (TSP) is a method for eliminating redundant 3D Gaussian primitives in dynamic scene reconstruction by evaluating their cumulative impact on the reconstruction error over time [S1, unofficial]. It distinguishes itself from static pruning methods by aggregating sensitivity scores across multiple training poses and timesteps, thereby identifying Gaussians that contribute negligibly to the dynamic scene's appearance across the entire temporal sequence [S1, unofficial].
## How it works
**Inputs and Outputs**
The input consists of the set of 3D Gaussians $\mathcal{G} = \{\mathcal{G}_1, \dots, \mathcal{G}_N\}$ and the set of training views $\mathcal{P}_{gt}$ containing camera poses $\phi$ and timesteps $t$ [S1, unofficial]. The output is an updated set $\mathcal{G}'$ containing only Gaussians whose temporal sensitivity score $\tilde{U}_{\mathcal{G}_i}$ exceeds a pruning threshold $\tau$ [G].

**Data Structures**
Each $\mathcal{G}_i$ stores its 3D mean $\mu_i$, rotation quaternion $q_i$, scale vector $s_i$, and opacity $\alpha_i$ [G]. In dynamic settings, these parameters are functions of time $t$ via a deformation field [S1, unofficial]. A scalar sensitivity score $\tilde{U}_{\mathcal{G}_i}$ is stored per Gaussian and initialized to zero [S1, unofficial]. Exact memory layouts and bit-packing schemes are not given in the sources.

**Algorithm Steps**
1. For each Gaussian $\mathcal{G}_i \in \mathcal{G}$, initialize $\tilde{U}_{\mathcal{G}_i} = 0$ [S1, unofficial].
2. For each training view $(\phi, t) \in \mathcal{P}_{gt}$, render the image $I_{\mathcal{G}_t}(\phi)$ using the current Gaussian parameters [G].
3. Compute the gradient of the rendered image with respect to the projected Gaussian value $g_i$ [S1, unofficial].
4. Square the gradient $\left( \nabla_{g_i} I_{\mathcal{G}_t}(\phi) \right)^2$ and accumulate it into $\tilde{U}_{\mathcal{G}_i}$ [S1, unofficial].
5. After iterating over all views, prune any $\mathcal{G}_i$ where $\tilde{U}_{\mathcal{G}_i} < \tau$ [G].

**Formula**
The temporal sensitivity score $\tilde{U}_{\mathcal{G}_i}$ approximates the second-order sensitivity to the $L_2$ loss:
$$
\tilde{U}_{\mathcal{G}_i} \approx \nabla_{g_i}^2 L_2 \approx \sum_{\phi, t \in \mathcal{P}_{gt}} \left( \nabla_{g_i} I_{\mathcal{G}_t}(\phi) \right)^2
$$
Where $\tilde{U}_{\mathcal{G}_i}$ is the TSP score for Gaussian $\mathcal{G}_i$, $g_i$ is the value of $\mathcal{G}_i$ projected onto image space, $\mathcal{P}_{gt}$ is the set of training poses and timesteps, and $I_{\mathcal{G}_t}(\phi)$ is the rendered image at pose $\phi$ and timestep $t$ [S1, unofficial].

**Parameters**
$\mathcal{P}_{gt}$ is the set of training poses and timesteps used for sensitivity aggregation [S1, unofficial]. The pruning threshold $\tau$ is not given in the sources [G].

**Edge Cases and Pitfalls**
Gradient computation depends on the deformation field at time $t$, making gradients inherently time-dependent [S1, unofficial]. Calculating gradients for all Gaussians across all training views is expensive, so TSP is applied periodically during training to reduce neural inference load [S1, unofficial]. TSP relies on gradients from discrete training frames and may not fully address floaters that drift at unseen timestamps [S1, unofficial].
## Subtopics

### [Sensitivity Calculation and Pruning](11423-sensitivity-calculation-and-pruning.md)
Sensitivity Calculation and Pruning is a method to eliminate 3D Gaussians that have no impact on training images by calculating sensitivity using the gradient of total image energy with respect to parameters.

## Operating characteristics
* **Time Complexity:** $O(N \cdot |\mathcal{P}_{gt}|)$, where $N$ is the number of Gaussians and $|\mathcal{P}_{gt}|$ is the number of training views/timesteps [G].
* **Memory Complexity:** $O(N)$ to store the sensitivity scores [G].
* **Performance:** Integrating TSP into DeformableGS accelerates rendering by 6.78× on average while maintaining neural-field fidelity and using 10× fewer primitives [S1, unofficial].
* **Strengths:** Reduces redundant primitives, stabilizes temporal pruning, and lowers deformation cost [S1, unofficial].
* **Limitations:** Relies on gradients from discrete training frames, potentially overlooking floaters [S1, unofficial].
## Background
Temporal Sensitivity Pruning was introduced in the context of Speedy Deformable 3D Gaussian Splatting (SpeeDe3DGS) [S1, unofficial]. It builds on DeformableGS and aims to bridge the efficiency-fidelity gap in dynamic scene reconstruction by removing low-impact Gaussians via temporally aggregated sensitivity analysis [S1, unofficial].
## Sources
[S1] SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping, https://speede3dgs.github.io/, fetched 2026-10-29 (unofficial)
