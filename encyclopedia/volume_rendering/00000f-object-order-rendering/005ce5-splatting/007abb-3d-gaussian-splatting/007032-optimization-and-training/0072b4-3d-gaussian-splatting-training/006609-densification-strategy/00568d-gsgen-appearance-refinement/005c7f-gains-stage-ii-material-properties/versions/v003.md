# GAINS Stage II: Material Properties

Also called: GAINS Material Optimization, Joint Material and Lighting Optimization

## Overview
This method jointly optimizes material properties $M = \{a_j, r_j, m_j\}$ and environment lighting $L$ over 7000 additional iterations to resolve the ill-posed nature of inverse rendering from sparse views [S1]. It distinguishes itself from its parent [GSGEN Appearance Refinement](15753-gsgen-appearance-refinement.md) by introducing segmentation-based intra-class consistency, intrinsic image decomposition priors, and multi-illuminated score distillation to regularize material estimates and prevent overfitting [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Gaussian primitives $G$ (position, covariance, opacity, SH coefficients) from Stage I; material parameters $M = \{a_j, r_j, m_j\}$ (albedo, roughness, metallicity) for each Gaussian $j$; environment lighting $L$; input images $I_i$ with known intrinsics [S1].
*   **Outputs:** Optimized material parameters $M$, environment lighting $L$, and updated Gaussian class membership vectors $E_j$ [S1].

**Data Structures:**
*   **Gaussian Class Membership:** Each Gaussian $j$ is extended with a one-hot vector $E_j \in \{0, 1\}^K$, where $K$ is the number of semantic classes [S1]. $E_j$ encodes the Gaussian's class membership for segmentation guidance [S1].
*   **Material Parameters:** Stored per Gaussian as $a_j$ (albedo), $r_j$ (roughness), and $m_j$ (metallicity) [S1].

**Numbered Steps:**
1.  Extend Gaussian primitives with one-hot class membership vectors $E_j$ [S1].
2.  Sample $V=100$ novel viewpoints orbiting the scenery and render SH-colored images $\{\hat{I}_v\}_{v=1}^V$ [S1].
3.  Generate segmentation masks for each $\hat{I}_v$ using SAM and extract features $f_{v,s} = [g_{v,s}, h_{v,s}]$ using CLIP and DINOv2 [S1].
4.  Lift each mask and its features to the Gaussian that contributes most (α-blending wise) for that view [S1].
5.  Merge collected Gaussian objects from previous lifting operations using geometric and feature similarity scores to assign class labels $E_j$ [S1].
6.  Compute the IID loss $\mathcal{L}_{IID}$ using diffuse albedo $\hat{A}_i$ from Teamwork (or RGB2X for outdoor data) [S1].
7.  Render relit images $R_{mat}(C_j, G, M, E_l)$ from novel views $C_j$ under randomly selected lighting $E_l$ from a predetermined set [S1].
8.  Compute the MI-SDS loss on the noisy diffusion latent $Z_{jl}$ [S1].
9.  Combine all losses and optimize $M$ and $L$ for 7000 iterations [S1].

**Formulas:**
The Intra-Class Consistency loss $\mathcal{L}_{ICC}$ is defined as [S1]:
$$
\mathcal{L}_{ICC} = \frac{1}{|S_i|} \sum_{s_i \in S_i} \gamma(|s_i|) \cdot \left( \mathcal{L}_{r,m} + \mathcal{L}_a + \mathcal{L}_e \right)
$$
Where the components are [S1]:
$$
\mathcal{L}_{r,m} = \text{Var}(R_{s_i}) + \text{Var}(M_{s_i})
$$
$$
\mathcal{L}_a = \left( (1-R_{s_i}) + M_{s_i} \right) \cdot \frac{1}{3} \sum_{c=1}^3 \text{Var}(A_{s_i}^{(c)})
$$
$$
\mathcal{L}_e = \left( (1-M_{s_i}) + R_{s_i} \right) \cdot E_{s_i}
$$
The scaling function is [S1]:
$$
\gamma(|s_i|) = \exp\left(25 \cdot \frac{|I|}{|s_i|}\right)
$$
where $|I|$ is the total image area and $|s_i|$ is the number of pixels in the mask [S1]. The IID loss is [S1]:
$$
\mathcal{L}_{IID} = \beta(\tau) \cdot ||A_i - \hat{A}_i||_2^2
$$
where $\beta(\tau)$ is a linearly decreasing weight based on iteration step $\tau$ [S1]. The MI-SDS loss is [S1]:
$$
\mathcal{L}_{MI-SDS} = \mathbb{E}_{t,\epsilon} w(t) ||\epsilon_\phi(Z_{jl}; t) - \epsilon||_2^2
$$
where $Z_{jl} = \alpha_t R_{mat}(C_j, G, M, E_l) + \sigma_t \epsilon$ [S1].

**Parameters:**
*   $\lambda_{ICC} = 0.1$ [S1]
*   $\lambda_{IID} = 2$ [S1]
*   $\lambda_{MI-SDS} = 0.0001$ [S1]
*   $\lambda_{TV} = 0.1$ [S1]
*   $V = 100$ (number of sampled novel viewpoints) [S1]
*   MI-SDS guidance scale: 100 [S1]
*   MI-SDS start step: 3000 [S1]
*   Optimization iterations: 7000 [S1]

**Edge Cases and Pitfalls:**
*   **Ill-posedness:** Multiple combinations of material $M$ and lighting $L$ produce similar appearances, leading to ambiguous estimates, especially with sparse views [S1]. Mitigated by segmentation, IID, and diffusion priors [S1].
*   **IID View-Inconsistency:** IID diffuse albedo estimates may be view-inconsistent [S1]. Mitigated by weighting the loss with $\beta(\tau)$, which linearly decreases over iterations [S1].
*   **Specular/Metallicity IID:** IID supervision is avoided for specular roughness and metallicity as these parameters are less robust and exhibit more inconsistencies across views [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by 7000 optimization iterations, rendering 100 novel views for segmentation lifting, and diffusion model inference for MI-SDS [S1].
*   **Memory Complexity:** Requires storing one-hot class vectors $E_j$ for all Gaussians and caching features/masks during the lifting phase [S1].
*   **Strengths:** Produces robust, relightable material properties even from sparse inputs by regularizing against overfitting [S1].
*   **Limitations:** Relies on external models (SAM, CLIP, DINOv2, Teamwork/RGB2X, Diffusion) which may introduce errors or inconsistencies [S1]. The method handles potentially imprecise segmentation masks and view-inconsistent IID estimates through weighting and variance minimization rather than assuming perfect inputs [S1].

## Background
GAINS (Gaussian-Based Inverse Rendering from Sparse Multi-view Captures) was introduced by P. Noras et al. in 2024 [S1]. Stage II specifically addresses the joint optimization of material properties and environment lighting [S1]. The method is designed for inverse rendering from sparse multi-view captures, aiming to produce intrinsic images and environment lighting suitable for relighting [S1].

## Sources
[S1] GAINS: Gaussian-Based Inverse Rendering from Sparse Multi-view Captures, https://doi.org/10.1007/978-3-032-37602-2_18, fetched 2026-10-29
