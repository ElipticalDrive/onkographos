# Camera Augmentation

Also called: Intrinsic/Extrinsic perturbation, Perspective Augmentation

## Overview
Camera augmentation perturbs camera parameters during training to improve robustness against small image misalignments and to prevent the learned 3D representation from collapsing towards major viewing directions [S1, S3]. It deviates from standard fixed-camera assumptions (e.g., EG3D) by explicitly introducing variability in intrinsics (focal length, principal point, roll) and extrinsics (radius, rotation) [S1, S3]. This builds on [Camera Class Structure](3022-camera-class-structure.md) by treating camera parameters as stochastic variables rather than constants [G].

## How it works
**Inputs and Outputs**
- **Inputs**: Base camera parameters (focal length $f$, principal point $(c_x, c_y)$, radius $r$, roll $\phi$, rotation matrix $R$), dataset-specific hyperparameters (mean and standard deviation values), and training epoch $t$ [S1, S2, S3].
- **Outputs**: Perturbed camera parameters used for ray generation [S1, S2, S3].

**Data Structures**
Camera parameters are stored as floating-point values [G]. For rotation, [S2] parameterizes Euler angles using their cosine and sine to avoid discontinuities at $\theta = 0$, rather than optimizing the angles directly.

**Numbered Steps**
1. **Sample Focal Length**: Draw $f'$ from a normal distribution $\mathcal{N}(\mu_f, \sigma_f)$ [S1]. For FFHQ, $\mu_f = 18.83$ and $\sigma_f = 1.0$ [S1]. For AFHQ, $\mu_f = 18.83$ and $\sigma_f = 1.5$ [S1].
2. **Sample Camera Radius**: Draw $r'$ from $\mathcal{N}(2.7, 0.1)$ [S1].
3. **Sample Principal Point**: Draw $(c_x', c_y')$ from $\mathcal{N}(256, \sigma_c)$ [S1]. For FFHQ, $\sigma_c = 14$ [S1]. For AFHQ, $\sigma_c = 25$ [S1].
4. **Sample Camera Roll**: Draw $\phi'$ from $\mathcal{N}(0, \sigma_\phi)$ [S1]. For FFHQ, $\sigma_\phi = 2^\circ$ [S1]. For AFHQ, $\sigma_\phi = 6^\circ$ [S1].
5. **Construct Camera**: Use $f'$, $r'$, $(c_x', c_y')$, $\phi'$, and the base rotation to form the final camera matrix [G].
6. **Determine Angle Range**: Calculate the current maximum augmentation angle $\theta_{\text{max}}$ based on the training epoch $t$ [S2]. The schedule linearly increases $\theta_{\text{max}}$ from $0^\circ$ to $15^\circ$ over 100 epochs, defining the sampling range $[-\theta_{\text{max}}, \theta_{\text{max}}]$ [S2].
7. **Sample Angle**: For each real image patch, randomly and independently sample an angle $\theta_z$ from the current range [S2].
8. **Apply Rotation**: Construct the rotation matrix $R_z$ for rotation around the z-axis (height axis):
   $$R_z = \begin{pmatrix} \cos \theta_z & -\sin \theta_z & 0 \\ \sin \theta_z & \cos \theta_z & 0 \\ 0 & 0 & 1 \end{pmatrix}$$
   [S2] notes that while Euler angles $\theta_z, \theta_y, \theta_x$ are possible, optimizing directly is difficult due to discontinuities; thus, the cosine and sine are carried as the data structure.
9. **Transform Patch**: Apply perspective augmentation on the height axis using the sampled angle [S2].
10. **Select Sampling Strategy**: Alternate between two modes based on training progress [S3].
    - **Mode 1 (Delta Distribution)**: Fixed camera pose $\Phi_0$ for the reference view [S3].
    - **Mode 2 (Sophisticated Distribution)**: Uniformly sample camera rotation on the surface of a unit sphere and uniformly sample radius $r \in [0.4, 1.0]$ [S3].
11. **Schedule Transition**: Gradually shift from Mode 1 to Mode 2 as training progresses [S3].
12. **Add Noise**: Add Gaussian noise to the camera pose sampling phase in Mode 2 to perturb poses further [S3].
13. **Sample Intrinsics**: Uniformly sample Field of View (FOV) in the range $[50^\circ, 70^\circ]$ to provide zoom in/out augmentation [S3].

**Formulas**
- Normal sampling: $x \sim \mathcal{N}(\mu, \sigma)$ draws a value from a Gaussian distribution with mean $\mu$ and standard deviation $\sigma$ [S1].
- Perspective rotation: $R_z(\theta_z)$ applies a rotation of $\theta_z$ around the z-axis (height axis), where $\theta_z \in [-\theta_{\text{max}}, \theta_{\text{max}}]$ and $\theta_{\text{max}}$ schedules linearly from $0^\circ$ to $15^\circ$ over 100 epochs [S2].
- Sphere sampling: Camera rotation is drawn uniformly from the unit sphere surface, and radius $r$ is drawn uniformly from $[0.4, 1.0]$ [S3].

**Parameters**
- **FFHQ Focal Length**: $\mathcal{N}(18.83, 1.0)$ [S1].
- **AFHQ Focal Length**: $\mathcal{N}(18.83, 1.5)$ [S1].
- **Camera Radius**: $\mathcal{N}(2.7, 0.1)$ [S1] or Uniform $[0.4, 1.0]$ [S3].
- **Principal Point**: $\mathcal{N}(256, 14)$ for FFHQ [S1], $\mathcal{N}(256, 25)$ for AFHQ [S1].
- **Camera Roll**: $\mathcal{N}(0, 2^\circ)$ for FFHQ [S1], $\mathcal{N}(0, 6^\circ)$ for AFHQ [S1].
- **Perspective Angle**: Linear schedule $0^\circ \to 15^\circ$ over 100 epochs [S2].
- **FOV**: Uniform $[50^\circ, 70^\circ]$ [S3].

**Edge Cases and Pitfalls**
- **Discontinuities**: Directly optimizing Euler angles can cause discontinuities at $\theta = 0$ [S2]. Use sine/cosine parameterization or quaternions if optimizing rotations [G].
- **Training Stability**: Starting with a fixed camera (Delta distribution) helps stabilize early training before introducing diverse poses [S3].
- **Distribution Mismatch**: Parameters follow specific distributions (Normal for FFHQ/AFHQ intrinsics, Uniform for NeuralLift-360 poses/FOV); mixing them breaks the intended augmentation effect [S1, S3].

## Subtopics

### [Pose Augmentation for FFHQ](20236-pose-augmentation-for-ffhq.md)
A training technique that perturbs camera poses during the generation of 3D-aware models to address the lack of capability to model precise 3D structures from different vertical angles. It sets itself apart from standard fixed-camera training by explicitly oversampling vertical perspectives, ensuring better coverage of varied vertical perspectives than the base dataset distribution.

### Diverse Camera Pose and Intrinsics Sampling
A training strategy involving diverse sampling of camera poses and intrinsics to prevent the 3D object from collapsing towards major viewing directions and to augment viewing direction [S3]. It sets itself apart by alternating between a fixed reference view and a sophisticated sphere-sampled distribution, gradually shifting as training progresses [S3].

## Operating characteristics
- **Time Complexity**: Not given in the sources [G].
- **Memory Complexity**: Not given in the sources [G].
- **Strengths**: Improves robustness to misalignment [S1], prevents 3D collapse [S3], and enhances diversity [S2].
- **Limitations**: Not given in the sources [G].
- **When to use**: When training 3D-aware models where robustness to small image misalignment is required [S1], or when preventing the 3D representation from collapsing towards major viewing directions is necessary [S3].
- **When not to use**: When strict geometric consistency with a known fixed camera is required for evaluation or downstream tasks [G].

## Background
Originated in the context of 3D-aware generative models. [S1] introduced it in "Real-Time Radiance Fields for Single-Image Portrait View Synthesis" to handle real-world image misalignments, deviating from EG3D's fixed camera. [S2] applied perspective augmentation in "SinGRAF" for single-scene learning. [S3] proposed diverse sampling in "NeuralLift-360" for lifting in-the-wild 2D photos to 3D objects.

## Sources
[S1] Real-Time Radiance Fields for Single-Image Portrait View Synthesis, https://doi.org/10.1145/3592460, fetched 2026-10-27
[S2] SinGRAF: Learning a 3D Generative Radiance Field for a Single Scene, https://doi.org/10.1109/cvpr52729.2023.00822, fetched 2026-10-29
[S3] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
