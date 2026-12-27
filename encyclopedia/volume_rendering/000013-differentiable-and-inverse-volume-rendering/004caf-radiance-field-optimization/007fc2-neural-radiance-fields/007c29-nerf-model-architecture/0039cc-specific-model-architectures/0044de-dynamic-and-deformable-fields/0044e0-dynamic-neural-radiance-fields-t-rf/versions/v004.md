# Dynamic Neural Radiance Fields (TöRF)
Also called: Time-of-Flight Radiance Fields, TöRF

## Overview
TöRF is a dynamic neural radiance field method that reconstructs dynamic scenes by optimizing a radiance field against raw Time-of-Flight (ToF) sensor measurements (phasors) and RGB images, rather than relying on data-driven priors or processed depth maps [S1, unofficial][S2, unofficial]. It enables high-fidelity novel-view synthesis of dynamic scenes from a potentially moving camera pair (color and C-ToF), providing superior accuracy compared to methods like NSFF and space-time neural irradiance fields [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of synchronized RGB images and raw ToF sensor measurements (phasors) captured from a moving color camera and a C-ToF camera pair. The ToF input consists of raw phasor data rather than processed depth maps [S1, unofficial][S2, unofficial].
*   **Outputs:** A dynamic radiance field model capable of rendering novel-view RGB images and ToF phasor images for arbitrary viewpoints and times.

**Data Structures:**
The method uses two neural networks:
1.  **Static Network ($F_{\theta}^{\text{stat}}$):** A 5D function mapping position $\mathbf{x}_t$ and viewing direction $\boldsymbol{\omega}_0$ to static density $\sigma^{\text{stat}}$, static radiance $L_s^{\text{stat}}$, and static radiant intensity $I_s^{\text{stat}}$ [S2, unofficial].
2.  **Dynamic Network ($F_{\theta}^{\text{dyn}}$):** A 6D function mapping position $\mathbf{x}_t$, viewing direction $\boldsymbol{\omega}_0$, and time $\tau$ to dynamic density $\sigma^{\text{dyn}}$, dynamic radiance $L_s^{\text{dyn}}$, dynamic radiant intensity $I_s^{\text{dyn}}$, and a blending weight $b(\mathbf{x}_t, \tau)$ [S2, unofficial].

**Numbered Steps:**
1.  **Network Forward Pass:** For a given ray parameterized by origin $\mathbf{x}$, direction $\boldsymbol{\omega}_0$, time $\tau$, and sample point $\mathbf{x}_t$ along the ray:
    *   Compute static outputs: $(\sigma^{\text{stat}}, L_s^{\text{stat}}, I_s^{\text{stat}}) = F_{\theta}^{\text{stat}}(\mathbf{x}_t, \boldsymbol{\omega}_0)$.
    *   Compute dynamic outputs: $(\sigma^{\text{dyn}}, L_s^{\text{dyn}}, I_s^{\text{dyn}}, b) = F_{\theta}^{\text{dyn}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau)$ [S2, unofficial].
2.  **Blending:** Blend the static and dynamic network outputs using the position- and time-dependent blending weight $b(\mathbf{x}_t, \tau)$ predicted by the dynamic network. This produces the blended density $\sigma^{\text{blend}}$, blended radiance $L_s^{\text{blend}}$, and blended radiant intensity $I_s^{\text{blend}}$ [S2, unofficial].
3.  **Volume Rendering (RGB):** Render the RGB image by integrating the blended density and radiance along the ray from near plane $t_n$ to far plane $t_i$ (or $t_f$), using the standard transmittance $T^{\text{blend}}$ [S2, unofficial]:
    $$L_{\text{RGB}}(\mathbf{x}, \boldsymbol{\omega}_0, \tau) = \int_{t_n}^{t_i} T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau) \sigma^{\text{blend}}(\mathbf{x}_t, \tau) L_s^{\text{blend}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau) dt$$
4.  **Volume Rendering (ToF):** Render the ToF phasor response by integrating the squared transmittance, blended density, blended radiant intensity, and a windowing function $W$ along the ray from $t_n$ to $t_f$ [S2, unofficial]:
    $$L_{\text{ToF}}(\mathbf{x}, \boldsymbol{\omega}_0, \tau) = \int_{t_n}^{t_f} \frac{T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau)^2}{\|\mathbf{x} - \mathbf{x}_t\|^2} \sigma^{\text{blend}}(\mathbf{x}_t, \tau) I_s^{\text{blend}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau) W(2 \|\mathbf{x} - \mathbf{x}_t\|) dt$$
5.  **Optimization:** Optimize the network parameters $\theta$ by minimizing a loss function between the rendered RGB/ToF outputs and the input RGB/phasor images [S2, unofficial].

**Formulas:**
*   Blending Weight: $b(\mathbf{x}_t, \tau)$ is predicted by $F_{\theta}^{\text{dyn}}$ [S2, unofficial].
*   RGB Rendering: $L_{\text{RGB}}(\mathbf{x}, \boldsymbol{\omega}_0, \tau) = \int_{t_n}^{t_i} T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau) \sigma^{\text{blend}}(\mathbf{x}_t, \tau) L_s^{\text{blend}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau) dt$ [S2, unofficial].
*   ToF Rendering: $L_{\text{ToF}}(\mathbf{x}, \boldsymbol{\omega}_0, \tau) = \int_{t_n}^{t_f} \frac{T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau)^2}{\|\mathbf{x} - \mathbf{x}_t\|^2} \sigma^{\text{blend}}(\mathbf{x}_t, \tau) I_s^{\text{blend}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau) W(2 \|\mathbf{x} - \mathbf{x}_t\|) dt$ [S2, unofficial].

**Parameters:**
*   Input: Raw ToF sensor measurements (phasors) [S1, unofficial].
*   Camera Setup: Moving color camera and C-ToF camera pair [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Weak Signals:** Raw phasor measurements handle weakly-reflecting regions (e.g., dark objects like computer monitors) better than processed depth maps, as TöRF falls back on triangulation cues when phasor magnitudes are small [S2, unofficial].
*   **Depth Range:** TöRF mitigates limitations of modern depth sensors, such as restricted working depth range, by using raw phasors [S1, unofficial].

## Operating characteristics
*   **Accuracy:** Provides superior accuracy compared to NSFF and space-time neural irradiance fields [S1, unofficial].
*   **Input Efficiency:** Reduces the requirement on the number of input views by integrating measured scene depths (via phasors) in the learning process [S1, unofficial].
*   **Hardware:** Requires synchronized RGB and C-ToF camera data [S2, unofficial].
*   **Strengths:** High-fidelity novel-view synthesis of dynamic scenes; robustness to weak reflections and depth range limitations; ability to handle moving cameras [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires specialized ToF sensor hardware; complexity of modeling raw phasor responses [S1, unofficial][S2, unofficial].

## Background
TöRF was introduced by Alldieck et al. in 2021 [S1, unofficial][S2, unofficial]. It addresses the limitations of monocular RGB-only dynamic NeRF methods by incorporating depth information from a ToF sensor. Unlike methods that use processed depth maps, TöRF uses raw phasor measurements, which provide advantages in handling weakly-reflecting regions and restricted depth ranges [S1, unofficial]. The method builds on the principle of blending static and dynamic radiance field components, similar to approaches by Gao et al. [S2, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] TöRF: Time-of-Flight Radiance Fields for Dynamic Scene View Synthesis, https://doi.org/10.48550/arxiv.2109.15271, fetched 2026-10-29 (unofficial)
