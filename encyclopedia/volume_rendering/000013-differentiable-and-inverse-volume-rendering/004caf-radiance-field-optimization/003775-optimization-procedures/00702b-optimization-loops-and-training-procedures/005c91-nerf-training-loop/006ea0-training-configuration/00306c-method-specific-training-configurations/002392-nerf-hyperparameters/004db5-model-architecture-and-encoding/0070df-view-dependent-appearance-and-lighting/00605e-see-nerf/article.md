# See-NeRF

Also called: See-NeRF framework, Sensor-Physics Grounded Deblurring HDR NeRF

## Overview
See-NeRF is a unified sensor-physics grounded NeRF framework for sharp High Dynamic Range (HDR) novel view synthesis from single-exposure blurry Low Dynamic Range (LDR) images and corresponding event data [S1, unofficial]. It solves the problem of recovering sharp 3D radiance from blurry inputs by explicitly modeling the physical imaging process of both RGB and event sensors, thereby bridging the sensor-physics mismatch that plagues methods like EvHDR-NeRF [S1, unofficial]. Unlike its siblings which may apply tone mapping directly to 3D points or ignore event generation characteristics, See-NeRF decouples the scene representation from the sensor response, using differentiable Camera Response Function (CRF) models to align rendered radiance with sensor measurements [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A single blurry LDR RGB image $\mathcal{I}_{LDR}$, corresponding event data $B$, and camera poses $p(t)$ estimated via event-guided COLMAP [S1, unofficial].
*   **Outputs:** Sharp HDR novel view images and LDR images at arbitrary exposures [S1, unofficial].

**Data Structures:**
1.  **NeRF Network ($F_\theta$):** A multi-layer perceptron (MLP) with parameters $\theta$ [S1, unofficial]. It takes positional encoding of 3D point $\mathbf{o}$ and view direction $\mathbf{d}$ as input and outputs raw HDR radiance $\mathbf{e} \in \mathbb{R}^3$ and density $\sigma \in \mathbb{R}$ [S1, unofficial].
2.  **RGB CRF Model:** Three separate MLPs ($f_{crf}$), one for each RGB color channel [S1, unofficial].
3.  **Event CRF Model:**
    *   **Delay Coefficient MLP ($f_{ev}$):** Maps event sensor pixel radiance to a delay coefficient $\epsilon$ [S1, unofficial].
    *   **Offset Estimator ($h$):** Estimates temporal delay offset from input events and subtracts it [S1, unofficial].

**Positional Encoding:**
Hierarchical positional encoding is used for position $\gamma_o(\cdot)$ and direction $\gamma_d(\cdot)$ [S1, unofficial]:
$$ \gamma_M(x) = \{\sin(2^m\pi x), \cos(2^m\pi x)\}_{m=0}^{M} $$

**Algorithm Steps:**

1.  **Scene Representation:**
    Sample $N$ points along a ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, unofficial]. For each point $i$, query the NeRF network:
    $$ (\mathbf{e}_i, \sigma_i) = F_\theta(\gamma_o(\mathbf{o}_i), \gamma_d(\mathbf{d}_i)) $$
    where $\mathbf{e}_i$ is the raw HDR radiance and $\sigma_i$ is the volume density [S1, unofficial].

2.  **Volume Rendering (Latent HDR Radiance):**
    Compute the latent sharp HDR radiance $E(x,y,p(t))$ at pixel $(x,y)$ for camera pose $p(t)$ using standard volume rendering [S1, unofficial]:
    $$ E(x,y,p(t)) = \sum_{i=1}^{N} T_i (1-\exp(-\sigma_i \delta_i)) \mathbf{e}_i $$
    where $\delta_i$ is the distance between adjacent sampled points, and $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance [S1, unofficial].

3.  **Raw HDR Pixel Simulation:**
    Discretely sample $b+1$ time points $\{t_i\}_{i=0}^b$ within the exposure interval $[t_{start}, t_{end}]$ [S1, unofficial]. Calculate weights $w_i$ based on these time points [S1, unofficial]. Compute the predicted raw HDR pixel value by summing the weighted radiance at sampled time points [S1, unofficial]:
    $$ \hat{\mathcal{I}}_{HDR}(x,y) = \sum_{i=0}^{b} w_i E(x,y,p(t_i)) $$
    where $b=4$ is a hyperparameter [S1, unofficial].

4.  **Physically Grounded RGB CRF Model:**
    Convert the raw HDR pixel value to LDR to match the input supervision signal [S1, unofficial]. Apply the learned CRF in the log domain using three separate MLPs $f_{crf}$ for each color channel [S1, unofficial]:
    $$ \hat{\mathcal{I}}_{LDR}(x,y) = f_{crf}(\ln(\hat{\mathcal{I}}_{HDR}(x,y) \Delta t_{exp})) $$
    where $\Delta t_{exp} = t_{end} - t_{start}$ is the exposure time [S1, unofficial].

5.  **Latency-Aware Event CRF Model:**
    *   **Bayer Pattern Adaptation:** Input the $b+1$ scene radiance values $\{E(x,y,p(t_i))\}_{i=0}^b$ into an RGGB Bayer pattern to obtain event sensor pixel radiance values $E_{ev}(x,y,p(t_i))$ [S1, unofficial].
    *   **Delay Coefficient Calculation:** Calculate the delay coefficient $\epsilon_i$ using the MLP $f_{ev}$ [S1, unofficial]:
        $$ \epsilon_i = f_{ev}(E_{ev}(x,y,p(t_i))) $$
    *   **Latency Synthesis:** Synthesize event latency using a second-order low-pass filter [S1, unofficial]:
        $$ L^{i}_{lp} = (1-\epsilon_i)L^{i-1}_{lp} + \epsilon_i E_{ev}(p(t_i)) $$
        with initialization $L^0_{lp} = E_{ev}(p(t_0))$ [S1, unofficial].
    *   **Ideal Event Count:** Calculate the estimated event numbers $\hat{B}'(t_i, t_{i+1})$ using the contrast threshold $\Theta$ [S1, unofficial]:
        $$ \hat{B}'(t_i, t_{i+1}) = \text{floor}\left(\frac{\ln(L^{i+1}_{lp}) - \ln(L^{i}_{lp})}{\Theta}\right) $$
    *   **Temporal Delay Compensation:** Compensate for temporal delay by estimating an offset $h(B(t_i, t_{i+1}))$ from input events and subtracting it [S1, unofficial]:
        $$ \hat{B}(t_i, t_{i+1}) = \hat{B}'(t_i, t_{i+1}) - h(B(t_i, t_{i+1})) $$

6.  **Optimization:**
    Jointly optimize the NeRF network and the two CRF models by minimizing the combined loss function [S1, unofficial]:
    $$ \mathcal{L} = \lambda \mathcal{L}_{evs} + \mathcal{L}_{ldr} $$
    where:
    *   LDR Loss: $\mathcal{L}_{ldr} = \sum_{(x,y)\in \mathcal{X}} ||\hat{\mathcal{I}}_{LDR}(x,y) - \mathcal{I}_{LDR}(x,y)||^2_2$ [S1, unofficial].
    *   Event Loss: $\mathcal{L}_{evs} = \sum_{(x,y)\in \mathcal{X}} \sum_{i=0}^{b-1} ||\hat{B}(t_i, t_{i+1}) - B(t_i, t_{i+1})||^2_2$ [S1, unofficial].
    *   $\lambda = 0.005$ is the weight for event loss [S1, unofficial].
    *   $\mathcal{X}$ denotes all pixels of the camera sensor [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SeeNeRF:
    def __init__(self, nerf_model, rgb_crf_models, event_delay_mlp, 
                 num_time_intervals=4, contrast_threshold=0.5):
        """
        Initialize See-NeRF components.
        
        Args:
            nerf_model: MLP F_theta taking encoded pos/dir, outputting (radiance, density).
            rgb_crf_models: List of 3 MLPs for R, G, B channels.
            event_delay_mlp: MLP f_ev for delay coefficient.
            num_time_intervals: b, number of intervals (total b+1 points). Default 4.
            contrast_threshold: Theta, minimum detectable brightness change.
        """
        self.nerf = nerf_model
        self.rgb_crf = rgb_crf_models  # List of 3 MLPs
        self.event_delay_mlp = event_delay_mlp
        self.b = num_time_intervals
        self.Theta = contrast_threshold
        # Weights w_i are calculated from time points {t_i} as in [37]. Not given in the sources.
        self.weights = torch.ones(self.b + 1) / (self.b + 1) 

    def forward(self, rays_o, rays_d, poses, exposure_start, exposure_end, 
                events, ldr_images):
        """
        Forward pass computing losses.
        
        Args:
            rays_o: Origin of rays [N, 3].
            rays_d: Direction of rays [N, 3].
            poses: Camera poses at different times [b+1, 4, 4].
            exposure_start: t_start.
            exposure_end: t_end.
            events: Input event data B.
            ldr_images: Input LDR images I_LDR.
            
        Returns:
            total_loss, ldr_loss, ev_loss.
        """
        t_start = exposure_start
        t_end = exposure_end
        delta_t = t_end - t_start
        
        # 1. Sample time points
        time_points = torch.linspace(t_start, t_end, self.b + 1)
        
        # 2. Volume Rendering for each time point
        latent_hdr_radiance = []
        for t_idx, t in enumerate(time_points):
            pose = poses[t_idx]
            radiance = self._volume_render(rays_o, rays_d, pose)
            latent_hdr_radiance.append(radiance)
        latent_hdr_radiance = torch.stack(latent_hdr_radiance, dim=0)  # [b+1, N, 3]
        
        # 3. Raw HDR Pixel Simulation
        weights = self.weights.view(-1, 1, 1).to(latent_hdr_radiance.device)
        raw_hdr_pixel = torch.sum(weights * latent_hdr_radiance, dim=0)  # [N, 3]
        
        # 4. RGB CRF Model
        log_raw_hdr = torch.log(raw_hdr_pixel * delta_t + 1e-6)
        ldr_predicted = torch.zeros_like(log_raw_hdr)
        for c in range(3):
            ldr_predicted[:, c] = self.rgb_crf[c](log_raw_hdr[:, c])
        
        # 5. Event CRF Model
        # Apply RGGB Bayer pattern to radiance values to obtain event sensor pixel radiance E_ev.
        # Not given in the sources.
        ev_radiance = self._apply_bayer_pattern(latent_hdr_radiance)  # [b+1, N, 1]
        
        # Delay Coefficient Calculation
        epsilon = self.event_delay_mlp(ev_radiance)  # [b+1, N, 1]
        
        # Latency Synthesis (Low-pass filter)
        L_lp = torch.zeros_like(ev_radiance)
        L_lp[0] = ev_radiance[0]
        for i in range(1, self.b + 1):
            L_lp[i] = (1 - epsilon[i]) * L_lp[i-1] + epsilon[i] * ev_radiance[i]
            
        # Ideal Event Count
        ln_L_lp = torch.log(L_lp + 1e-6)
        diff_ln = ln_L_lp[1:] - ln_L_lp[:-1]  # [b, N, 1]
        ideal_event_count = torch.floor(diff_ln / self.Theta)  # [b, N, 1]
        
        # Temporal Delay Compensation
        # Estimate temporal delay offset h(B) from input events. Implementation details in supplementary materials of [S1, unofficial].
        offset = self._estimate_event_offset(events)  # [b, N, 1]
        predicted_event_count = ideal_event_count - offset
        
        # 6. Loss Calculation
        ldr_loss = torch.mean((ldr_predicted - ldr_images) ** 2)
        ev_loss = torch.mean((predicted_event_count - events) ** 2)
        lambda_ev = 0.005
        total_loss = lambda_ev * ev_loss + ldr_loss
        
        return total_loss, ldr_loss, ev_loss

    def _volume_render(self, rays_o, rays_d, pose):
        """
        Perform volume rendering for a single pose.
        Returns latent HDR radiance E(x,y,p(t)).
        """
        # Transform rays to world space if necessary
        # Sample N points along rays
        # Query NeRF for (e, sigma)
        # Compute transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_j delta_j)
        # Compute radiance E = sum T_i (1 - exp(-sigma_i delta_i)) e_i
        # Standard volume rendering step [G]
        pass

    def _apply_bayer_pattern(self, radiance):
        """
        Apply RGGB Bayer pattern to radiance values to simulate event sensor input.
        """
        # Apply RGGB Bayer pattern to radiance values to obtain event sensor pixel radiance E_ev.
        # Not given in the sources.
        pass

    def _estimate_event_offset(self, events):
        """
        Estimate temporal delay offset h(B) from input events.
        """
        # Estimate temporal delay offset h(B) from input events.
        # Implementation details in supplementary materials of [S1, unofficial].
        pass
```

**Parameters:**
*   $b$: Number of time intervals minus one. Value: 4. Trade-off between performance and training time [S1, unofficial].
*   $\Delta t_{exp}$: Exposure time ($t_{end} - t_{start}$) [S1, unofficial].
*   $\lambda$: Weight for event loss. Value: 0.005 [S1, unofficial].
*   $\Theta$: Contrast threshold. Minimum detectable brightness change lower bound [S1, unofficial].

**Pitfalls:**
*   Applying tone mapping/CRF directly to 3D points (as in HDR-NeRF) ignores sensor-physics mismatches, leading to suboptimal HDR and deblurring results because rendered outputs do not align with supervision signals [S1, unofficial].
*   Event generation in low-light regions may exhibit significant delay and quantifiable errors due to the fixed contrast threshold $\Theta$ [S1, unofficial].

## Operating characteristics
*   **Complexity:** The method requires joint optimization of the NeRF network and two CRF models (RGB and Event). The event CRF involves a low-pass filter and offset estimation, adding computational overhead compared to standard NeRF [S1, unofficial].
*   **Performance:** Achieves state-of-the-art HDR and deblurring novel view synthesis results on synthetic and real datasets (e.g., RealWorld-Challenge) using single-exposure blurry LDR images and events [S1, unofficial].
*   **Strengths:** Explicitly models the radiance-to-measurement process for both RGB and event sensors, ensuring physical consistency [S1, unofficial]. Leverages spatial and temporal dynamic information in events to enhance sharp HDR 3D representation learning [S1, unofficial].
*   **Limitations:** Requires corresponding event data, which is not available in standard NeRF datasets. Relies on event-guided COLMAP for pose estimation during exposure [S1, unofficial].

## Background
See-NeRF was proposed to address the limitations of existing methods like EvHDR-NeRF, which extend HDR-NeRF by applying tone mapping to 3D points without considering event generation characteristics [S1, unofficial]. The method is grounded in the physical imaging principles of RGB and event sensors, aiming to bridge the gap between physical scene dynamics and sensor output [S1, unofficial]. It builds on the shared principles of view-dependent appearance and lighting, specifically by removing the view direction condition from color prediction to prevent spurious correlations, although See-NeRF focuses on HDR and deblurring rather than just view-dependent appearance [S1, unofficial].

## Sources
[S1] Seeing through Light and Darkness: Sensor-Physics Grounded Deblurring HDR NeRF from Single-Exposure Images and Events, https://arxiv.org/abs/2601.15475v4, fetched 2026-10-26 (unofficial)
