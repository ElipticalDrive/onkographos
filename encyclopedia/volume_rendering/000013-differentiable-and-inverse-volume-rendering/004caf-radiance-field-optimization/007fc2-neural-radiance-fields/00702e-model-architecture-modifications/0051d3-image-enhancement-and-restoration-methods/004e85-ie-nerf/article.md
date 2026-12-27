# IE-NeRF

Also called: IE-NeRF Pipeline, Image-dependent NeRF with transient mask inpainting, Inpainting Enhanced NeRF

## Overview
IE-NeRF is a Neural Radiance Field variant that enhances novel view synthesis in uncontrolled, "in-the-wild" environments by separating static scene rendering from transient occlusions (e.g., pedestrians, vehicles) using an image-dependent transient mask and a pre-trained inpainting module [S1]. It differs from NeRF-W by using a single MLP to predict both static properties and a 2D transient mask instead of a 3D transient field, and avoids external semantic segmentation priors by learning the mask end-to-end within the rendering pipeline [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of uncontrolled images $\{I_i\}$ with corresponding camera poses [S1].
*   **Outputs:** A continuous volumetric representation of the static scene producing static color $\mathbf{c}_s$ and density $\sigma_s$, and a pixel-wise transient mask probability $M_{ij}$ for each pixel $j$ in image $i$ [S1].

**Data Structures and Layout:**
1.  **CNN Encoder ($E_E$):** Encodes input image $I_i$ into a feature latent vector $\boldsymbol{\ell}_i \in \mathbb{R}^d$ [S1].
2.  **NeRF MLPs:**
    *   **MLP$_{\theta_1}$:** 8 fully connected layers with 256 hidden units [S1]. Input: Integrated Positional Encoding (IPE) of ray position $\gamma_x(\mathbf{r}(t))$ [S1]. Output: Static density $\sigma(t)$ and intermediate feature $\mathbf{z}_i(t)$ [S1].
    *   **MLP$_{\theta_2}$:** Input: Directional encoding $\gamma_d(\mathbf{d})$, intermediate feature $\mathbf{z}_i(t)$, and original position $(x,y,z)$ [S1]. Output: Image-dependent radiance $\mathbf{c}_i(t)$ and transient mask embedding $\boldsymbol{\ell}_t$ [S1].
    *   **Transient Mask Head:** Linear layers $E_\phi$ mapping $\boldsymbol{\ell}_t$ and 2D pixel location $\mathbf{l}_{ij}$ [S1]. Output: Transient mask probability $M_{ij}$ [S1].
    *   **Static Color Head:** A fully connected layer with 128 channels and Sigmoid activation [S1]. Input: $\mathbf{c}_i(t)$ [S1]. Output: Static RGB color $\mathbf{c}_s$ [S1].
3.  **Inpainting Module ($G_\Delta$):** Uses the pre-trained LaMa model [S1].
    *   **Architecture:** ResNet-like with 3 downsampling blocks, 12 residual blocks using Fast Fourier Convolution (FFC), and 3 upsampling blocks [S1].
    *   **Input:** Four-channel tensor $\mathbf{x}' = \text{stack}(\mathbf{x} \odot \mathbf{m}, \mathbf{m})$, where $\mathbf{x}$ is the masked image and $\mathbf{m}$ is the binary thresholded mask [S1].
    *   **Output:** Restored static image $I_{ri}$ and repaired depth map $D_{ri}$ [S1].

**Numbered Steps:**
1.  **Feature Encoding:** Encode each input image $I_i$ into a latent vector $\boldsymbol{\ell}_i$ using $E_E$ [S1].
2.  **Ray Sampling:** Sample points $t_k$ along the camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ using mip-NeRF cone casting [S1].
3.  **Static Feature Extraction:** Compute static density $\sigma(t)$ and intermediate feature $\mathbf{z}_i(t)$ via $\text{MLP}_{\theta_1}[\gamma_x(\mathbf{r}(t))]$ [S1].
4.  **Radiance and Mask Embedding Prediction:** Compute image-dependent radiance $\mathbf{c}_i(t)$ and transient embedding $\boldsymbol{\ell}_t$ via $\text{MLP}_{\theta_2}[\gamma_d(\mathbf{d}), \mathbf{z}_i(t)]$ [S1].
5.  **Transient Mask Generation:** Generate pixel-wise transient mask probability $M_{ij}$ using linear layers $E_\phi$ mapping $\mathbf{l}_{ij}$ and $\boldsymbol{\ell}_t$: $M_{ij} = E_\phi(\mathbf{l}_{ij}, \boldsymbol{\ell}_t)$ [S1].
6.  **Volumetric Rendering:** Render the static scene image $\hat{C}_i(\mathbf{r})$ and depth $D_{si}(\mathbf{r})$ using the static density $\sigma(t)$ and radiance $\mathbf{c}_i(t)$ [S1].
7.  **Inpainting:** Apply the transient mask $M_{ij}$ to the original image $I_i$ to create a masked image, then feed it into $G_\Delta$ to produce the restored static image $I_{ri}$ [S1]. Render depth $D_{si}$ from the static NeRF, then inpaint it using $G_\Delta$ guided by $M_{ij}$ to produce the repaired depth map $D_{ri}$ [S1].
8.  **Optimization:** Update $\theta$ and $E_E$ by minimizing the total loss $L$ [S1].

**Formulas:**
*   **NeRF Preliminary:**
    $$ [\sigma(t), \mathbf{z}_i(t)] = \text{MLP}_{\theta_1}[\gamma_x(\mathbf{r}(t))] $$
    $$ \mathbf{c}_i(t) = \text{MLP}_{\theta_2}[\gamma_d(\mathbf{d}), \mathbf{z}_i(t)] $$
    where $\theta = [\theta_1, \theta_2]$ are learnable weights [S1].

*   **Volumetric Rendering:**
    $$ \hat{C}_i(\mathbf{r}) = \sum_{k=1}^K T(t_k) \alpha(\sigma(t_k)\delta_k) \mathbf{c}_i(t_k) $$
    where $T(t_k) = \exp\left(-\sum_{k'=1}^{k-1} \sigma(t_{k'})\delta_{k'}\right)$ [S1].

*   **Transient Loss ($L_t$):** Balances occlusion and reconstruction errors:
    $$ L_t = \sum_{ij} (1 - M_{ij}) \|\mathbf{C}(\mathbf{r}_{ij}) - \hat{\mathbf{C}}_s(\mathbf{r}_{ij})\|^2 + \lambda M_{ij} \|\mathbf{C}_s(\mathbf{r}_{ij}) - \hat{\mathbf{C}}_s(\mathbf{r}_{ij})\|^2 $$
    where $\mathbf{C}(\mathbf{r}_{ij})$ is the observed color, $\hat{\mathbf{C}}_s$ is the rendered static color, $\mathbf{C}_s$ is the ground truth static color, and $\lambda$ balances static/transient components [S1].

*   **Depth Loss ($L_{depth}$):**
    $$ L_{depth} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|D_{si}(\mathbf{r}) - D_{ri}(\mathbf{r})\|^2 $$
    where $D_{si}$ is rendered static depth, $D_{ri}$ is the repaired depth map, and $\mathcal{R}$ is the ray batch [S1].

*   **Total Loss:**
    $$ L = \alpha \sum_{ij} L_s + \beta \sum_{ij} L_t + \gamma \sum_i L_{LPIPS} + \rho \sum_i L_{depth} $$
    where $\alpha, \beta, \gamma, \rho$ are weights for the static, transient, perceptual (LPIPS), and depth losses respectively [S1].

*   **Frequency Regularization (RegFre-IPE):**
    $$ \gamma'_L(t, T; \mathbf{x}) = \gamma_L(\mathbf{x}) \odot \omega(t, T, L) $$
    where $\omega^i(t, T, L)$ is a linearly increasing frequency mask based on current iteration $t$, max iteration $T$, max frequency $L$, and transient mask factor $r$:
    $$ \omega^i(t, T, L) = \begin{cases} \left(1 - \lfloor \frac{t \cdot L}{T} \rfloor \right) \cdot r & \text{if } i \le \lfloor \frac{t \cdot L}{T} \rfloor + 3 \\ \left(\frac{t \cdot L}{T} - \lfloor \frac{t \cdot L}{T} \rfloor \right) \cdot r & \text{if } \lfloor \frac{t \cdot L}{T} \rfloor + 3 < i \le \lfloor \frac{t \cdot L}{T} \rfloor + 6 \\ 0 & \text{if } i > \lfloor \frac{t \cdot L}{T} \rfloor + 6 \end{cases} $$
    (The source omits the definition for the intermediate range $\lfloor \frac{t \cdot L}{T} \rfloor + 3 < i \le \lfloor \frac{t \cdot L}{T} \rfloor + 6$ [G].)

**Parameters:**
*   **MLP Architecture:** 8 layers, 256 hidden units for $\sigma$; 128 units for color/mask heads [S1].
*   **IPE:** Integrated Positional Encoding used as the positional encoding scheme, modified by RegFre-IPE during training [S1].
*   **$\lambda$:** Balances static/transient components in $L_t$ [S1].
*   **$\alpha, \beta, \gamma, \rho$:** Weights for static, transient, perceptual (LPIPS), and depth losses [S1].
*   **$L$:** Hyperparameter determining the maximum encoded frequency in the positional encoding [S1].
*   **$r$:** Transient mask factor, defined as the ratio of transient pixels to the total image area [S1].

**Pitfalls and Edge Cases:**
*   **Small Datasets:** The method struggles with sparse inputs because the transient mask lacks sufficient information to guarantee accurate inpainting [S1].
*   **Blurry Results:** Inpainting modules may produce blurry results or view inconsistencies [S1]. Mitigated by using LPIPS loss inside the mask and depth supervision [S1].
*   **High-Frequency Instability:** High-frequency signals cause instability in transient separation [S1]. Mitigated by initiating training with raw inputs devoid of positional encoding and incrementally boosting frequency amplitude using a linearly increasing frequency mask $\omega$ [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Follows standard NeRF evaluation complexity with mip-NeRF cone casting for multiscale representations [S1].
*   **Measured Performance:** On the Phototourism dataset (Brandenburg Gate), IE-NeRF achieved PSNR 25.33, SSIM 0.898, and LPIPS 0.158, outperforming NeRF (18.90/0.816/0.232), NeRF-W (24.17/0.891/0.167), and Ha-NeRF (24.04/0.877/0.139) [S1].
*   **Scaling:** Performance degrades with sparse inputs or small datasets [S1].
*   **Strengths:** Effectively separates static and transient components in uncontrolled environments without requiring 3D transient fields or external semantic segmentation models [S1].
*   **Limitations:** Struggles with small datasets; inpainting artifacts may persist if the mask is inaccurate; camera pose inaccuracies affect performance [S1].

## Background
IE-NeRF was proposed by Wang et al. from Sun Yat-sen University and Pengcheng Laboratory, published in 2024 [S1]. It builds on the NeRF architecture [Parent](3065-nerf-hyperparameters.md) and addresses the limitations of NeRF-W, which uses a 3D transient field, and prior-assisted methods like SF-NeRF, which rely on semantic segmentation [S1]. It is evaluated on the Phototourism dataset, including scenes like Brandenburg Gate, Sacre Coeur, Trevi Fountain, and Taj Mahal [S1].

## Sources
[S1] IE-NeRF: Exploring transient mask inpainting to enhance neural radiance fields in the wild, https://doi.org/10.1016/j.neucom.2024.129112, fetched 2026-10-27
