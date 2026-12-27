# Space-time Neural Irradiance Fields

Also called: ST-NIF, Space-time Neural Irradiance Fields for Free-Viewpoint Video

## Overview
Space-time Neural Irradiance Fields (ST-NIF) renders free-viewpoint videos from a single monocular RGB-D video stream by learning a 4D spatiotemporal radiance field [S2]. It extends the static NeRF representation by introducing time $t$ as an explicit input to the neural network, allowing the model to predict color and density for dynamic scenes [S1, unofficial][S2]. Unlike sibling methods that rely on explicit deformation fields or scene flow to warp canonical coordinates, ST-NIF directly maps spatiotemporal locations to irradiance, relying on carefully designed auxiliary losses to resolve the severe motion-appearance ambiguity inherent in single-view dynamic reconstruction [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of $N_f$ RGB-D images $I_t: u \rightarrow (c, d)$ at discrete time steps $t \in \{1, \dots, N_f\}$, where $u=(u,v)$ are 2D pixel coordinates, along with their corresponding camera calibration matrices $P_t$ [S2].
*   **Output:** A rendered RGB image and depth map for a novel camera pose at any time $t$ within the sequence [S2].

**Data Structures:**
*   **Neural Network:** A Multi-Layer Perceptron (MLP) $F: (x, t) \rightarrow (c, \sigma)$ [S2].
    *   **Architecture:** Identical to the original NeRF MLP [S2].
    *   **Hidden Layers:** 8 hidden layers [S2].
    *   **Activations:** The first 8 layers use 1024 units (instead of the standard 256) [S2].
    *   **Output Layer:** 4 units (3 for color $c$, 1 for density $\sigma$) [S2].
*   **Positional Encoding:** Applied to spatial coordinates $x$ and time $t$ using 4 frequency bands [S2].
*   **Time Normalization:** Time $t$ is normalized to the range $[-1, 1]$ [S2].

**Numbered Steps:**
1.  **Ray Batch Selection:** Randomly draw $N_r = 1024$ rays from an input frame $I_t$ without replacement [S2].
2.  **Ray Parameterization:** A ray $r$ at time $t$ is defined by a pixel location $u$ and camera calibration $P_t$ [S2]. The ray is parameterized such that the parameter $s$ denotes scene depth by setting the directional vector $d$ so its projection onto the principal ray has a unit norm in camera space [S2]. The ray is defined as $r(s) = o + sd$, where $o$ is the camera center [S2].
3.  **Network Query:** For each ray, sample points along the depth range $[s_n, s_f]$ [S2]. Query the MLP $F(x, t)$ to obtain density $\sigma$ and color $c$ [S2].
4.  **Volume Rendering:** Compute the rendered color $\hat{C}(r, t)$ and depth $\hat{D}(r, t)$ using numerical quadrature [S2].
5.  **Static Scene Sampling:** Form a sample pool $X$ by taking the union of all sampling locations along all rays of all frames [S2]. Exclude points closer to any observed surface than a threshold $\epsilon$ [S2]. Randomly draw a fixed number of locations from $X$, add small random jitters, and randomly assign a time $t'$ to each sample $x$ such that $(x, t')$ is not close to any scene surfaces [S2].
6.  **Loss Computation:** Calculate the total loss $L$ as a weighted sum of four components [S2].
7.  **Optimization:** Update MLP weights via gradient descent for 800k iterations [S2].

**Formulas:**
*   **Color Reconstruction Loss ($L_{color}$):** Minimizes the difference between rendered color and ground truth for input viewpoints [S2]:
    $$ L_{color} = \sum_{(r,t) \in R} \| \hat{C}(r,t) - C(r,t) \|^2 $$
*   **Depth Reconstruction Loss ($L_{depth}$):** Constrains the predicted depth to match input depth data [S2]:
    $$ L_{depth} = \sum_{(r,t) \in R} \left\| \frac{1}{\hat{D}(r,t)} - \frac{1}{D(r,t)} \right\|^2 $$
    where $D(r,t)$ is the input depth [S2].
*   **Empty-Space Loss ($L_{empty}$):** Encourages zero density in the region between the camera and the first visible surface to prevent haze-like artifacts [S2]:
    $$ L_{empty} = \sum_{(r,t) \in R} \int_{s_n}^{d_t(u)-\epsilon} \sigma(r(s), t) \, ds $$
    where $d_t(u)$ is the scene depth for pixel $u$ at time $t$, and $\epsilon = 0.05 \cdot (s_f - s_n)$ is the empty-space margin [S2].
*   **Static Scene Loss ($L_{static}$):** Constrains the MLP on the jittered sample pool $X$ at randomly chosen times $t'$ to handle disoccluded regions [S2]. The exact mathematical formulation is not provided in the sources [S2].
*   **Total Loss:** Combines all components linearly [S2]:
    $$ L = L_{color} + \alpha L_{depth} + \beta L_{empty} + \gamma L_{static} $$

**Parameters:**
*   **Batch Size ($N_r$):** 1024 rays [S2].
*   **Empty-Space Margin ($\epsilon$):** $0.05 \cdot (s_f - s_n)$ [S2].
*   **Positional Encoding Bands:** 4 [S2].
*   **Training Iterations:** 800,000 [S2].
*   **Loss Weights ($\alpha, \beta, \gamma$):** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Motion-Appearance Ambiguity:** Single-video reconstruction is severely under-constrained; geometry can be arbitrarily warped if appearance changes compensate [S2].
*   **Haze-like Artifacts:** Caused by predicted depth being a weighted sum of depths along the ray; addressed by $L_{empty}$ [S2].
*   **Disocclusion Artifacts:** Unconstrained hidden spaces cause artifacts when viewed from novel angles; addressed by $L_{static}$ [S2].
*   **Input Requirement:** Requires RGB-D data; monocular RGB-only input is not supported by this specific formulation [S2].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 48 hours for a network with about 100 video frames [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Simple architecture (direct time input); handles dynamic scenes without explicit deformation fields; produces geometrically correct novel view synthesis when auxiliary losses are applied [S2].
*   **Limitations:** Requires depth input; prone to artifacts if losses are not carefully tuned; single-view ambiguity limits geometric accuracy compared to multi-view methods [S1, unofficial][S2].
*   **When to use:** Free-viewpoint video rendering from a single moving camera with known depth [S2].

## Background
*   **Origin:** Proposed by Xian et al. in 2020 [S2].
*   **History:** It is one of the early methods to extend NeRF to dynamic scenes by simply adding time as an input, preceding more complex deformation-based approaches like D-NeRF or Neural Scene Flow Fields [S1, unofficial][S2].
*   **Usage:** Used for free-viewpoint video synthesis from monocular RGB-D streams [S2].

## Sources
[S1] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S2] Space-time Neural Irradiance Fields for Free-Viewpoint Video, https://doi.org/10.1109/cvpr46437.2021.00930, fetched 2026-10-28
