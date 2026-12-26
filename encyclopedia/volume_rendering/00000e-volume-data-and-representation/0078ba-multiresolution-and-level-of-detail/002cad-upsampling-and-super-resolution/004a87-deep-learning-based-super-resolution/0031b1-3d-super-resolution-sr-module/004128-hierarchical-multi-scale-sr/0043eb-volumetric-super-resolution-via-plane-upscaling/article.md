# Volumetric Super-Resolution via Plane Upscaling

Also called: Neural Volume Super-Resolution, SR Model F

## Overview
This method super-resolves 3D scenes by applying a 2D image super-resolution network $F$ directly to the learned 2D feature planes of a volumetric representation, rather than upscaling rendered images [S1, unofficial]. It sets itself apart from sibling methods by operating on the implicit representation's parameters (feature planes) to produce $\alpha$ times super-resolved versions of them, leveraging existing 2D SR architectures like EDSR [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Low-resolution (LR) learned positional feature planes $P_s = \{P_{xy}, P_{xz}, P_{yz}\}$ and a view-direction plane $P_{dir}$ for a scene $s$ [S1, unofficial].
*   **Output:** High-resolution (HR) positional feature planes $P_s^{HR}$ and the original $P_{dir}$ [S1, unofficial].
*   **SR Factor:** $\alpha$ (typical value: 4) [S1, unofficial].

**Data Structures**
*   **Feature Planes:** Each plane $P \in P_s$ is a 2D grid of feature vectors [S1, unofficial]. The number of channels $C$ is typically 48 [S1, unofficial]. The spatial resolution $N$ varies (e.g., 100, 400, 1600) [S1, unofficial].
*   **SR Model $F$:** An EDSR architecture with 32 residual blocks and 256 channels [S1, unofficial]. It takes LR planes as input and outputs HR planes [S1, unofficial].

**Steps**
1.  **Super-Resolution:** Apply model $F$ to each positional plane $P \in P_s \setminus \{P_{dir}\}$ independently to obtain HR planes $P^{HR}$ [S1, unofficial].
2.  **View-Direction Plane:** Use $P_{dir}$ as-is without super-resolution, as all points along a ray share the same viewing direction [S1, unofficial].
3.  **Rendering:** Render the scene using the HR planes $P^{HR}$, the original $P_{dir}$, and the decoder $G$ [S1, unofficial]. The rendered image is $\hat{I}_{SR}(r) = G(F(\theta_F, \theta_G), r)$ [S1, unofficial].

**Training**
Training alternates between three optimization steps chosen with probability ratios $f_{LR} : f_{HR} : f_{incon}$ [S1, unofficial]:
1.  **LR Loss ($L_{LR}$):** Minimize reconstruction error over LR training images [S1, unofficial].
2.  **HR Loss ($L_{HR}$):** Minimize reconstruction error over HR training images [S1, unofficial].
    $$L_{HR} = \sum_{s \in S_t, r \in I_{hr}^s} \| G(F(\theta_F, \theta_G), r) - I_{hr}^s(r) \|_2^2$$
3.  **Inconsistency Loss ($L_{incon}$):** Minimize the difference between GT LR views and downsampled HR views rendered by the model, using test scenes $S_e$ [S1, unofficial].
    $$L_{incon} = \sum_{s \in S_e} \| G(F(\theta_F, \theta_G), r) \downarrow_\alpha - I_{lr}^s(r) \|_2^2$$
    where $\downarrow_\alpha$ denotes downsampling by factor $\alpha$ [S1, unofficial].

**Parameters**
*   **Optimizer:** Adam [S1, unofficial].
*   **Learning Rate:** 0.0005 for decoder and feature planes, 0.00005 for SR model $F$ [S1, unofficial].
*   **Training Ratios:**
    *   Initial convergence: $f_{LR}=1, f_{HR}=1, f_{incon}=0$ [S1, unofficial].
    *   Test scene adaptation: $f_{LR}=1, f_{HR}=1, f_{incon}=10$ [S1, unofficial].

**Pitfalls**
*   **Overfitting:** Training $F$ only on training scenes $S_t$ causes poor generalization to unseen scenes $S_e$ because $F$ learns specific combinations of $v_p$ triplets [S1, unofficial]. This is solved by adding $L_{incon}$ using test scenes $S_e$ [S1, unofficial].
*   **Plane Resolution:** Too small $N$ cannot represent fine details; too large $N$ leads to visual artifacts due to limited training image resolution [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def train_volumetric_sr(model_G, model_F, optimizer_G, optimizer_F,
                        scenes_train, scenes_test, alpha=4,
                        f_lr=1, f_hr=1, f_incon=0, epochs=1000):
    total = f_lr + f_hr + f_incon
    p_lr, p_hr, p_incon = f_lr / total, f_hr / total, f_incon / total

    for _ in range(epochs):
        r = random.random()
        if r < p_lr:
            scene = random.choice(scenes_train)
            for img in scene.lr_images:
                rays = [random_sample_ray(img) for _ in range(4096)]
                rendered = render_scene(model_G, rays)
                loss = mse(rendered, img)
                optimizer_G.zero_grad()
                loss.backward()
                optimizer_G.step()
        elif r < p_lr + p_hr:
            scene = random.choice(scenes_train)
            hr_planes = [model_F(plane) for plane in model_G.positional_planes]
            for img in scene.hr_images:
                rays = [random_sample_ray(img) for _ in range(4096)]
                rendered = render_scene(model_G, rays, hr_planes)
                loss = mse(rendered, img)
                optimizer_G.zero_grad()
                optimizer_F.zero_grad()
                loss.backward()
                optimizer_G.step()
                optimizer_F.step()
        else:
            scene = random.choice(scenes_test)
            hr_planes = [model_F(plane) for plane in model_G.positional_planes]
            for img in scene.lr_images:
                rays = [random_sample_ray(img) for _ in range(4096)]
                rendered_hr = render_scene(model_G, rays, hr_planes)
                rendered_lr = downsample(rendered_hr, alpha)
                loss = mse(rendered_lr, img)
                optimizer_G.zero_grad()
                optimizer_F.zero_grad()
                loss.backward()
                optimizer_G.step()
                optimizer_F.step()

def random_sample_ray(image):
    return (random.uniform(0, image.width), random.uniform(0, image.height))

def render_scene(model, rays, planes=None):
    features = []
    for ray in rays:
        vp = [interpolate(plane, ray) for plane in (planes or model.positional_planes)]
        v_p = sum(vp) / len(vp)
        features.append(model.decoder(v_p))
    return features

def interpolate(plane, ray):
    x, y = ray
    x0, y0 = math.floor(x), math.floor(y)
    x1, y1 = x0 + 1, y0 + 1
    wx, wy = x - x0, y - y0
    return ((1 - wx) * (1 - wy) * plane[y0, x0] +
            wx * (1 - wy) * plane[y0, x1] +
            (1 - wx) * wy * plane[y1, x0] +
            wx * wy * plane[y1, x1])

def downsample(image, factor):
    return [[image[y][x] for x in range(0, image.width, factor)] 
            for y in range(0, image.height, factor)]

def mse(pred, target):
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** 
    *   Using positional + view-direction planes yields 29.6 dB and 30.8 dB PSNR [S1, unofficial].
    *   Using only positional planes yields 23.7 dB and 26.6 dB PSNR [S1, unofficial].
    *   PSNR for plane resolution N: N=100 yields 24.2 dB, N=400 yields 26.2 dB, N=1600 yields 29.6 dB (with artifacts) [S1, unofficial].
*   **Strengths:** Improves reconstruction performance by accounting for directional appearance changes [S1, unofficial].
*   **Limitations:** Overfitting to specific plane combinations if not trained with $L_{incon}$ [S1, unofficial]. Visual artifacts at very high plane resolutions [S1, unofficial].
*   **When to use:** When high-resolution details are needed and LR training images are available [S1, unofficial].
*   **When not to use:** When test scene data for $L_{incon}$ is unavailable and generalization to unseen scenes is critical, as the model will overfit to training scene plane combinations [S1, unofficial].

## Background
The method was proposed in "Neural Volume Super-Resolution" [S1, unofficial]. It builds on the idea of using 2D feature planes for 3D scene representation [S1, unofficial]. The SR model $F$ is trained to super-resolve these planes, leveraging existing 2D SR architectures like EDSR [S1, unofficial].

## Sources
[S1] Neural Volume Super-Resolution, https://doi.org/10.48550/arXiv.2212.04666, fetched 2026-10-30 (unofficial)
