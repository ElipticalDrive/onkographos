# NeRF-guided MDE Adaptation

Also called: MDE Adaptation via NeRF, Scene-specific MDE fine-tuning

## Overview
NeRF-guided MDE Adaptation is a process to adapt a pre-trained Monocular Depth Estimation (MDE) network to the specific scene's absolute geometry using a Neural Radiance Field (NeRF) as a prior [S1, unofficial]. It resolves ambiguities inherent in monocular depth estimation, such as the inability to distinguish surface convexity/concavity or determine the orientation of flat surfaces, by leveraging the multi-view consistency and absolute scale provided by the NeRF [S1, unofficial]. Unlike methods that only use MDE as a static regularizer, this approach jointly optimizes the NeRF parameters and the MDE network parameters to create a mutual reinforcement loop [S1, unofficial].

## How it works
The method jointly optimizes the NeRF parameters and the MDE network parameters by extracting depth from the MDE, aligning it with the NeRF-rendered depth via scale and shift parameters, and computing a consistency loss weighted by confidence masks [S1, unofficial].

**Inputs and Outputs:**
*   **Inputs:** A set of seen input images $S = \{I_i\}$, a pre-trained MDE network $G_\phi$ (initially with weights $G_{\phi,init}$), and a NeRF representation [S1, unofficial].
*   **Outputs:** Adapted MDE network parameters $\phi$, optimized NeRF parameters, and aligned depth maps [S1, unofficial].

**Data Structures:**
*   **NeRF Depth ($\bar{D}_i$):** Rendered depth map for image $I_i$ [S1, unofficial].
*   **MDE Depth ($D^*_i$):** Depth map extracted from $I_i$ using the current MDE network [S1, unofficial].
*   **Initial MDE Depth ($D^*_{i,init}$):** Depth map extracted from $I_i$ using the initial pre-trained MDE weights [S1, unofficial].
*   **Confidence Mask ($M_i(p)$):** A scalar value per pixel $p$ indicating the reliability of the depth estimate or NeRF rendering [S1, unofficial].
*   **Alignment Parameters ($w_i, q_i$):** Scale and shift parameters computed per image (or patch) via least squares [S1, unofficial].

**Numbered Steps:**
1.  **Render NeRF Depth:** For each seen view $I_i \in S$, render the depth map $\bar{D}_i$ from the current NeRF representation [S1, unofficial].
2.  **Extract MDE Depth:** Pass $I_i$ through the MDE network to obtain the relative depth map $D^*_i$ [S1, unofficial].
3.  **Compute Alignment:** Compute the scale $w_i$ and shift $q_i$ that best align the MDE depth to the NeRF depth via least-squares optimization between $D^*_i$ and $\bar{D}_i$ [S1, unofficial].
4.  **Compute Confidence:** Generate confidence masks $M_i(p)$ for seen views and $M_l(p)$ for unseen views to weight the losses and prevent error propagation from inaccurate depths [S1, unofficial].
5.  **Compute Losses:** Calculate the MDE adaptation loss, the seen-view consistency loss, the unseen-view consistency loss (if applicable), and the regularization loss [S1, unofficial].
6.  **Update:** Perform gradient descent to update both the NeRF parameters and the MDE network parameters $\phi$ simultaneously [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerf_guided_mde_adaptation(views_S, mde_net, nerf_model, optimizer):
    for epoch in range(max_epochs):
        for I_i in views_S:
            # 1. Render NeRF depth
            D_bar_i = nerf_model.render_depth(I_i)
            # 2. Extract MDE depth
            D_star_i = mde_net(I_i)
            # 3. Compute alignment parameters via least squares
            w_i, q_i = least_squares_align(D_star_i, D_bar_i)
            # 4. Compute confidence masks (if using confidence variant)
            M_i = compute_confidence_mask(I_i, D_bar_i)
            # 5. Compute losses
            loss_mde = compute_mde_loss(D_bar_i, D_star_i, w_i, q_i, M_i)
            loss_seen = compute_seen_loss(D_bar_i, D_star_i, w_i, q_i, M_i)
            loss_reg = compute_reg_loss(D_star_i, w_i, q_i)
            # 6. Update parameters
            optimizer.zero_grad()
            (loss_mde + loss_seen + loss_reg).backward()
            optimizer.step()

def least_squares_align(D_star, D_bar):
    # Computes scale w and shift q minimizing ||w*D_bar + q - D_star||^2
    cov = np.cov(D_bar.flatten(), D_star.flatten())
    w = cov[0, 1] / (cov[0, 0] + 1e-8)
    q = np.mean(D_star) - w * np.mean(D_bar)
    return w, q

def compute_confidence_mask(I, D_bar):
    # Placeholder for confidence modeling logic [G]
    # Typically derived from ray uncertainty or depth variance
    return np.ones_like(D_bar)

def compute_mde_loss(D_bar, D_star, w, q, M):
    sg_D_bar = np.stop_gradient(D_bar)
    term1 = np.abs(sg_D_bar - D_star)
    term2 = np.abs((w * sg_D_bar + q) - D_star)
    return np.sum(M * (term1 + term2))

def compute_seen_loss(D_bar, D_star, w, q, M):
    sg_D_star = np.stop_gradient(D_star)
    return np.sum(M * np.abs((w * sg_D_star + q) - D_bar))

def compute_reg_loss(D_star, w, q):
    # Requires D_star_init from initial weights
    return np.sum(np.abs((w * D_star_init + q) - D_star))
```

**Formulas:**
The primary MDE adaptation loss $L_{MDE}$ combines an absolute alignment term and a scale-shift aligned term, using the stop-gradient operator $\text{sg}(\cdot)$ on the NeRF depth to prevent gradients from flowing back to the NeRF through this specific loss component [S1, unofficial]:

$$
L_{MDE} = \sum_{I_i \in S} \sum_{p \in P} \left( \| \text{sg}(\bar{D}_i(p)) - D^*_i(p) \| + \| (w_i \cdot \text{sg}(\bar{D}_i(p)) + q_i) - D^*_i(p) \| \right)
$$

A regularization term $L_{reg}$ is added to preserve the local smoothness of the MDE adaptation, ensuring the adapted network does not deviate too drastically from its initial smooth predictions [S1, unofficial]:

$$
L_{reg} = \sum_{I_i \in S} \sum_{p \in P} \| (w_i \cdot \text{sg}(D^*_{i,init}(p)) + q_i) - D^*_i(p) \|
$$

When confidence modeling is incorporated, the losses are weighted by the confidence masks $M_i(p)$ [S1, unofficial]:

$$
L_{seen} = \sum_{I_i \in S} \sum_{p \in P} M_i(p) \cdot \| (w_i \cdot \text{sg}(D^*_i(p)) + q_i) - \bar{D}_i(p) \|
$$

$$
L_{unseen} = \sum_{I_l \in U} \sum_{p \in P} M_l(p) \cdot \| (w_l \cdot \text{sg}(\bar{D}^*_l(p)) + q_l) - \bar{D}_l(p) \|
$$

$$
L_{MDE} = \sum_{I_i \in S} \sum_{p \in P} M_i(p) \cdot \left( \| \text{sg}(\bar{D}_i(p)) - \bar{D}^*_i(p) \| + \| (w_i \cdot \text{sg}(\bar{D}_i(p)) + q_i) - \bar{D}^*_i(p) \| \right)
$$

**Parameters:**
*   **Learning Rate:** Typical values cited are $1 \cdot 10^{-2}$ for NeRF and $1 \cdot 10^{-5}$ for the MDE network [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Scheduling:** Cosine warmup learning rate scheduling [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Error Propagation:** Errors in either the few-shot NeRF or the estimated monocular depths can propagate and intensify during distillation if not checked [S1, unofficial]. Confidence modeling is required to mitigate this [S1, unofficial].
*   **Ambiguities:** MDE lacks awareness of scene-specific absolute depth and multi-view consistency, leading to ambiguities in surface convexity/concavity and flat surface orientation [S1, unofficial]. The NeRF prior is essential to resolve these [S1, unofficial].

## Subtopics

### Overall Training with Confidence
This variant incorporates confidence masks $M_i(p)$ and $M_l(p)$ into the loss functions for both NeRF and MDE training [S1, unofficial]. It prevents error propagation from inaccurate depths by weighting the depth consistency losses [S1, unofficial]. The framework trains NeRF and MDE simultaneously, where MDE provides a geometric prior to NeRF and NeRF provides absolute geometry to MDE [S1, unofficial]. The losses $L_{seen}$, $L_{unseen}$, and $L_{MDE}$ are redefined with the confidence weights as shown in the formulas above [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires rendering depth from the NeRF and passing images through the MDE network for every training step, in addition to the standard NeRF volume rendering and MDE forward pass [S1, unofficial]. The joint optimization increases the computational load compared to using MDE as a static regularizer [S1, unofficial].
*   **Memory Complexity:** Requires storing the NeRF parameters, MDE parameters, and intermediate depth maps for seen and unseen views [S1, unofficial]. Confidence masks add minor overhead [S1, unofficial].
*   **Strengths:** Resolves monocular depth ambiguities (convexity/concavity) by leveraging multi-view consistency [S1, unofficial]. Improves NeRF reconstruction quality in sparse-view settings by providing strong geometric priors [S1, unofficial].
*   **Limitations:** Relies on the quality of the initial MDE and NeRF [S1, unofficial]. If the NeRF is poorly initialized, the adaptation may converge to incorrect geometries [S1, unofficial]. Computationally more expensive due to joint training [S1, unofficial].
*   **When to use:** Sparse-view NeRF reconstruction where monocular depth priors are beneficial, and when the goal is to improve both the NeRF and the MDE's scene-specific accuracy [S1, unofficial].
*   **When not to use:** When computational resources are limited, or when the MDE is already highly accurate for the specific scene domain [S1, unofficial].

## Background
The method was proposed in the paper "DäRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation" [S1, unofficial]. It addresses the limitations of monocular depth estimation in the context of few-shot NeRF reconstruction [S1, unofficial]. The work builds on the idea that MDE networks lack scene-specific absolute depth priors and multi-view consistency, which leads to ambiguities in surface orientation and shape [S1, unofficial]. By adapting the MDE to the NeRF's geometry, the method creates a synergistic training process [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
