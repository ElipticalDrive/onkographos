# See-NeRF

Also called: See-NeRF framework, Sensor-Physics Grounded Deblurring HDR NeRF

## Overview
See-NeRF is a unified sensor-physics grounded NeRF framework for sharp High Dynamic Range (HDR) novel view synthesis from single-exposure blurry Low Dynamic Range (LDR) images and corresponding event data [S1, unofficial]. It solves the problem of recovering sharp 3D radiance from degraded 2D inputs by explicitly modeling the physical imaging process of both RGB and event sensors, rather than applying tone mapping directly to 3D points [S1, unofficial]. Unlike sibling methods such as [EvHDR-NeRF](16200-urbanir.md) which ignore sensor-physics mismatches, See-NeRF bridges the gap between physical scene dynamics and sensor output using differentiable Camera Response Function (CRF) models for both RGB and event streams [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A single blurry LDR RGB image $\mathcal{I}_{LDR}$, corresponding event data $B$, camera poses $p(t)$, and exposure parameters ($t_{start}, t_{end}$) [S1, unofficial].
*   **Outputs:** A trained neural radiance field $F_\theta$ representing actual HDR radiance $\mathbf{e}$ and density $\sigma$, enabling sharp HDR novel view synthesis [S1, unofficial].

**Data Structures:**
*   **NeRF Network $F_\theta$:** A dual-branch MLP (as defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md)) taking positional encoding of 3D point $\mathbf{o}$ and direction $\mathbf{d}$ as input [S1, unofficial]. It outputs raw HDR radiance $\mathbf{e}$ (3-channel vector) and density $\sigma$ (scalar) [S1, unofficial].
*   **RGB CRF Models:** Three separate MLPs $f_{crf}$ (one per color channel) mapping log-domain raw HDR pixel values to LDR values [S1, unofficial].
*   **Event CRF Models:**
    *   Delay coefficient MLP $f_{ev}$: Maps event sensor pixel radiance to a scalar delay coefficient $\epsilon$ [S1, unofficial].
    *   Offset estimation function $h(\cdot)$: Estimates temporal delay offset from input events (implementation details omitted in source [S1, unofficial]).

**Numbered Steps:**

1.  **Scene Representation:** For a 3D point $\mathbf{o}$ and viewing direction $\mathbf{d}$, compute raw HDR radiance $\mathbf{e}$ and density $\sigma$ using the NeRF network:
    $$ (\mathbf{e}, \sigma) = F_{\theta}(\gamma_o(\mathbf{o}), \gamma_d(\mathbf{d})) $$
    where $\gamma_M(x) = \{\sin(2^m\pi x), \cos(2^m\pi x)\}_{m=0}^{M}$ is the hierarchical positional encoding [S1, unofficial].

2.  **Time Discretization:** Discretely sample $b+1$ time points $\{t_i\}_{i=0}^b$ within the exposure interval $[t_{start}, t_{end}]$ [S1, unofficial]. The source uses $b=4$ as a trade-off between performance and training time [S1, unofficial].

3.  **Volume Rendering (Latent HDR):** For each time point $t_i$ and camera pose $p(t_i)$, render the latent sharp HDR radiance $E(x,y,p(t_i))$ at pixel $(x,y)$ using standard volume rendering:
    $$ E(x,y,p(t)) = \sum_{i=1}^{N} T_i (1-\exp(-\sigma_i \delta_i)) \mathbf{e}_i $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\delta_i$ is the distance between adjacent sampled 3D points, and $N$ is the number of samples per ray [S1, unofficial].

4.  **Raw HDR Pixel Synthesis:** Calculate the predicted raw HDR pixel value by summing the weighted radiance values at the sampled time points:
    $$ \hat{\mathcal{I}}_{HDR}(x,y) = \sum_{i=0}^{b} w_i E_i(x,y,p(t_i)) $$
    where $w_i$ are weights calculated based on the time points $\{t_i\}$ [S1, unofficial].

5.  **Physically Grounded RGB CRF:** Convert the raw HDR pixel value to the predicted LDR image $\hat{\mathcal{I}}_{LDR}$ using the learned CRF MLPs in the log domain:
    $$ \hat{\mathcal{I}}_{LDR}(x,y) = f_{crf}(\ln(\hat{\mathcal{I}}_{HDR}(x,y) \Delta t_{exp})) $$
    where $\Delta t_{exp} = t_{end} - t_{start}$ is the exposure time, and $f_{crf}$ operates separately on each color channel [S1, unofficial].

6.  **Event Sensor Simulation (Bayer Pattern):** Input the $b+1$ scene radiance values $\{E(x,y,p(t_i))\}_{i=0}^b$ into an RGGB Bayer pattern model to obtain the event sensor pixel radiance values $E_{ev}(x,y,p(t_i))$ [S1, unofficial].

7.  **Event CRF - Delay Coefficient:** Calculate the delay coefficient $\epsilon_i$ for each time step using the event CRF MLP:
    $$ \epsilon_i = f_{ev}(E_{ev}(x,y,p(t_i))) $$
    [S1, unofficial].

8.  **Event CRF - Latency Filtering:** Synthesize the event latency $L^{i}_{lp}$ using a second-order low-pass filter:
    $$ L^{i}_{lp} = (1-\epsilon_i)L^{i-1}_{lp} + \epsilon_i E_{ev}(p(t_i)) $$
    with initialization $L^0_{lp} = E_{ev}(p(t_0))$ [S1, unofficial].

9.  **Event CRF - Ideal Event Count:** Calculate the estimated number of events $\hat{B}'(t_i, t_{i+1})$ generated between time steps $t_i$ and $t_{i+1}$ using the contrast threshold $\Theta$:
    $$ \hat{B}'(t_i, t_{i+1}) = \left\lfloor \frac{\ln(L^{i+1}_{lp}) - \ln(L^{i}_{lp})}{\Theta} \right\rfloor $$
    [S1, unofficial].

10. **Event CRF - Delay Compensation:** Compensate for temporal delay by estimating an offset $h(B(t_i, t_{i+1}))$ from the input events and subtracting it to get the final estimated event count:
    $$ \hat{B}(t_i, t_{i+1}) = \hat{B}'(t_i, t_{i+1}) - h(B(t_i, t_{i+1})) $$
    [S1, unofficial].

11. **Optimization:** Jointly optimize the NeRF parameters $\theta$, the RGB CRF parameters, and the Event CRF parameters by minimizing the combined loss:
    $$ \mathcal{L} = \lambda \mathcal{L}_{evs} + \mathcal{L}_{ldr} $$
    where:
    $$ \mathcal{L}_{ldr} = \sum_{(x,y)\in \mathcal{X}} ||\hat{\mathcal{I}}_{LDR}(x,y) - \mathcal{I}_{LDR}(x,y)||^2_2 $$
    $$ \mathcal{L}_{evs} = \sum_{(x,y)\in \mathcal{X}} \sum_{i=0}^{b-1} ||\hat{B}(t_i, t_{i+1}) - B(t_i, t_{i+1})||^2_2 $$
    and $\mathcal{X}$ denotes all pixels of the camera sensor [S1, unofficial].

**Parameters:**
*   $b$: Number of time intervals minus one. Value: 4 [S1, unofficial].
*   $\lambda$: Weight for event loss. Value: 0.005 [S1, unofficial].
*   $\Theta$: Contrast threshold for event generation. Definition: Minimum detectable brightness change lower bound. Value: Not given in the sources.
*   $\Delta t_{exp}$: Exposure time ($t_{end} - t_{start}$).

**Pitfalls:**
*   Applying tone mapping/CRF directly to 3D point radiance (as in HDR-NeRF) ignores sensor-physics mismatches, leading to suboptimal HDR and deblurring results because rendered outputs do not align with supervision signals [S1, unofficial].
*   Event generation in low-light regions exhibits significant delay and quantifiable errors due to the fixed contrast threshold $\Theta$ [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Achieves state-of-the-art HDR and deblurring novel view synthesis results on synthetic and real datasets (RealWorld-Challenge) using single-exposure blurry LDR images and events [S1, unofficial].
*   **Strengths:** Explicitly models the radiance-to-measurement process for both RGB and event sensors, ensuring physical consistency [S1, unofficial]. Leverages spatial and temporal dynamic information in events to enhance sharp HDR 3D representation learning [S1, unofficial].
*   **Limitations:** Requires corresponding event data alongside blurry LDR images. Relies on event-guided COLMAP for pose estimation during exposure [S1, unofficial].

## Background
See-NeRF was proposed to address the limitations of existing methods like EvHDR-NeRF, which extend HDR-NeRF by applying tone mapping to 3D points without considering event generation characteristics [S1, unofficial]. The method is grounded in the physical imaging principles of RGB cameras (temporal integration and non-linear CRF) and event cameras (contrast thresholding and latency) [S1, unofficial]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by outputting actual radiance rather than camera-processed LDR radiance [S1, unofficial].

## Sources
[S1] Seeing through Light and Darkness: Sensor-Physics Grounded Deblurring HDR NeRF from Single-Exposure Images and Events, https://arxiv.org/abs/2601.15475v4, fetched 2026-10-26 (unofficial)
