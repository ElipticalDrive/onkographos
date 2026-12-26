# Holographic Computer-Generated Holography (CGH) Calculation

Also called: CGH Synthesis, Hologram Computation, Wavefront Reconstruction

## Overview
Holographic Computer-Generated Holography (CGH) Calculation generates the complex optical field required to reconstruct a 3D scene on a Spatial Light Modulator (SLM) or photographic plate [G]. It addresses the computational challenge of synthesizing interference patterns for volumetric, point, or polygonal scenes by propagating wavefields to a recording plane [G]. The family encompasses multiple scene representations, differing from [Holographic Stereogram](7067-holographic-stereogram.md) by computing continuous 2D wavefronts rather than discrete perspective views, and from [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md) by supporting layer-based, polygon-based, and volume-rendering approaches [G].

## Shared principles
CGH calculation computes the complex wavefield at a recording plane by propagating contributions from scene elements and summing them [G]. The propagation is modeled using scalar diffraction theory, typically via the Angular Spectrum Method (ASM) or Fresnel approximation [G]. Specific implementations vary by scene representation: voxels [808-volume-rendering-based-cgh-calculation.md], discrete points [13819-point-cloud-based-cgh-calculation.md], polygons [13818-polygon-based-cgh-generation.md], or depth layers [13372-layer-based-holographic-algorithm.md].

## Subtopics

### [Volume Rendering based CGH Calculation](808-volume-rendering-based-cgh-calculation.md)
Generates CGHs for 3D volume data by treating voxels as transparent objects with diffuse reflection properties. Unlike [Maximum Intensity Projection (MIP)](22016-hidden-surface-removal.md) which only displays objects with maximum voxel values, this approach simulates light propagation from a source to the voxel, diffuse reflection at the voxel, and propagation from the voxel to the viewpoint, allowing for the generation of clear holograms for transparent and multi-layer objects. It serves as an alternative to polygon-based methods, offering superior detail for volumetric data at the cost of significantly higher computational complexity.

### [Holographic Stereogram](7067-holographic-stereogram.md)
A Holographic Stereogram is a type of hologram composed of a series of discrete 2D perspective views of an object scene, where each view is visible only when the observer's eye is in the correct orientation relative to the holographic film plane. Specifically, a Horizontal-Parallax-Only (HPO) stereogram produces a view-dependent image that presents the corresponding perspective view in each horizontally displaced direction, functioning similarly to lenticular or parallax barrier displays. Unlike full-parallax methods that simulate wavefronts across the entire hologram plane, this method generates a fringe by combining laterally stepped camera views, allowing for computation at nearly interactive rates on specialized hardware.

### [Computational Phase Modulation (CGH Generation)](7284-computational-phase-modulation-cgh-generation.md)
Computational Phase Modulation generates Computer-Generated Holograms (CGH) by calculating the complex wavefield contributions of scene elements to a hologram plane, typically displayed on a Spatial Light Modulator (SLM). It solves the problem of reconstructing 3D light fields from digital scene data by explicitly modeling the diffraction of light from source elements to the modulator plane. It is distinguished from [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md) by its specific reliance on the "lens phase function" abstraction for sub-holograms and the "point-wise integration" summation model, and from [Layer-Based Holographic Algorithm](13372-layer-based-holographic-algorithm.md) by its direct point-to-plane propagation model rather than layer-by-layer accumulation.

### [Inverse Design Algorithm for Voxel-based CGVHs](8543-inverse-design-algorithm-for-voxel-based-cgvhs.md)
The Inverse Design Algorithm for Voxel-based Computer-Generated Volume Holograms (CGVHs) is a method for designing holographic structures that convert $N$ mutually incoherent transverse input modes $\{u_n\}$ into $N$ target modes $\{v_n\}$ with a one-to-one mapping. It optimizes the refractive index distribution within a 3D volume to achieve specific mode conversion efficiencies. Unlike direct forward calculation methods, this algorithm uses an iterative approach to select voxel distributions that maximize the overlap between propagated fields and target modes. It is distinguished from sibling methods by its reliance on a split-step Fourier Beam Propagation Method (BPM) and a local multi-objective criterion to select from a discrete set of pre-defined transverse voxel profiles.

### [Multiple Wavefront Recording Planes (WRP) with Horizontal Parallax Only (HPO)](10810-multiple-wavefront-recording-planes-wrp-with-horizontal-para.md)
This method generates computer-generated holograms (CGH) for point clouds by distributing the calculation across multiple parallel wavefront recording planes (WRPs) to handle occlusion and reduce computational load, specifically adapted for Horizontal Parallax Only (HPO) displays. It differs from full-parallax WRP methods by computing point contributions to 1D hololines rather than the full 2D plane, and from naive point-source summation by using pre-computed look-up tables (LUTs) and band-limited angular spectrum propagation to manage the high spatial bandwidth product (SBP) required for wide viewing angles.

### [Layer-Based Holographic Algorithm](13372-layer-based-holographic-algorithm.md)
The Layer-Based Holographic Algorithm calculates Computer-Generated Holograms (CGHs) by slicing a 3D scene into discrete parallel depth layers and numerically propagating the optical field from each layer to the hologram plane. It solves the computational bottleneck of large-scale FFT processors in hardware accelerators by utilizing 2D Inverse Fast Fourier Transforms (IFFTs) to compute optical field distributions, enabling real-time binocular color holography on embedded platforms. It sets itself apart from sibling methods like [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md) by processing planar slices rather than individual points, and from [Volume Rendering based CGH Calculation](808-volume-rendering-based-cgh-calculation.md) by explicitly managing discrete depth quantization.

### [Digital Hologram Numerical Reconstruction](13798-digital-hologram-numerical-reconstruction.md)
Digital Hologram Numerical Reconstruction computes the complex wavefield at a target plane from a recorded or computed hologram matrix, solving the inverse problem of optical propagation. It differs from sibling methods by focusing on the mathematical inversion of the diffraction integral (via Angular Spectrum or Fresnel approximations) rather than the physical setup [13993-holographic-reconstruction-system-setup.md] or the generation of the hologram itself [Parent](6884-holographic-computer-generated-holography-cgh-calculation.md) [G].

### [Polygon-based CGH generation](13818-polygon-based-cgh-generation.md)
The Polygon-based CGH generation method synthesizes computer-generated holograms by decomposing a 3D scene into a set of 2D polygonal surfaces, treating each surface as a continuous light-emitting element whose contribution is propagated to the hologram plane. It solves the computational bottleneck of point-cloud synthesis by reducing the number of scene elements required to approximate a geometry, thereby lowering the complexity of the wavefield superposition. The method is typically less computationally expensive than point-cloud synthesis when scene complexity is not high, because the number of polygons needed to approximate the scene is lower than the number of points in a point-cloud representation.

### [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md)
Point-Cloud Based CGH Calculation generates computer-generated holograms by discretizing a 3D scene into a finite set of points, treating each as a coherent point light source, and summing their propagated wavefields on the hologram plane. It is distinguished from [Polygon-based CGH generation](13818-polygon-based-cgh-generation.md) and [Layer-Based Holographic Algorithm](13372-layer-based-holographic-algorithm.md) by avoiding large-scale FFT circuits and complex mesh processing, making it highly suitable for hardware implementation. While computationally simpler than polygon-based or layer-based approaches, it suffers from high computational cost for large scenes and produces artifacts such as vivid boundaries and weak defocus blur compared to modern alternatives.

### [True 3D Hologram Calculation](14733-true-3d-hologram-calculation.md)
True 3D Hologram Calculation generates computer-generated holograms (CGH) for volumetric scenes by treating scene elements as point sources located at their actual 3D coordinates, rather than projecting them onto a single focal plane. It solves the problem of depth inconsistency in phase-only holographic displays by applying a specific phase correction to each object point, ensuring that the resulting wavefront remains smooth and consistent across the hologram plane. It differs from [Holographic Stereogram](7067-holographic-stereogram.md) and [Layer-Based Holographic Algorithm](13372-layer-based-holographic-algorithm.md) by preserving continuous depth cues without discretizing the scene into discrete layers or stereoscopic pairs, and from [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md) by explicitly incorporating a phase correction term to mitigate noise caused by rapid phase variations in true 3D configurations.

### [Diffraction-Engineered Holography (DEH)](15054-diffraction-engineered-holography-deh.md)
Diffraction-Engineered Holography (DEH) is a hologram synthesis method that optimizes a single complex wave field to reconstruct sharply focused images at object-existing planes and blurred images at other focal planes, thereby providing real-world-like defocus blur and photorealistic reconstruction. It sets itself apart from conventional methods by explicitly optimizing diffracted patterns at out-of-focus planes to enhance defocus blur while maintaining high image quality at in-focus planes, unlike siblings such as [nCGH](7284-computational-phase-modulation-cgh-generation.md) which exhibit weak defocus blur.

### [Holographic 3D display system based on SLM](16366-holographic-3d-display-system-based-on-slm.md)
This method uses a Spatial Light Modulator (SLM) and a reference light source to physically reconstruct a computer-generated hologram. It converts calculated holographic data into a visible 3D optical field by modulating incident light via electro-optic effects (LC) or mechanical reflection (DMD). It differs from pure calculation methods by focusing on the physical reconstruction pipeline using readily available components like reflective LCDs and LEDs.

### [Simultaneous Color Holography via End-to-End Optimization](17688-simultaneous-color-holography-via-end-to-end-optimization.md)
This method generates a full RGB hologram using a single Spatial Light Modulator (SLM) pattern illuminated simultaneously by red, green, and blue light sources, eliminating the need for field sequential color or multiple SLMs. It sets itself apart from Depth Division Multiplexing by directly optimizing the output hologram end-to-end rather than assigning colors to different depths, and from Bit Division Multiplexing by using a flexible framework with a perceptual loss function for direct optimization rather than a two-step lookup table process.

### [Holographic display](21939-holographic-display.md)
A holographic display is a three-dimensional imaging technique that reproduces the wavefield of a scene in physical space by modulating coherent light, allowing an observer to see a 3D image even when the original object is absent. It solves the limitation of traditional stereoscopic or parallax-based displays by recording and replaying all characteristics of light waves—including phase, amplitude, and wavelength—thereby providing natural focus cues and continuous parallax. Unlike its siblings, which often compromise on wavefront fidelity for computational or hardware feasibility, a pure holographic display aims for no perceptual difference between the natural object and the hologram.

### Ray-tracing Method for Full-Parallax CGHs
- **Definition**: Calculates computer-generated holograms by simulating ray paths to remove hidden surfaces and render realistic material properties [S1, unofficial].
- **Steps**: Cast rays from every elementary hologram into virtual objects [S1, unofficial]. Determine the traveling paths of the rays [S1, unofficial]. Consider intersection with objects, absorption, reflection, and refraction during path calculation [S1, unofficial]. Express multiple reflections and refractions by casting additional rays into the reflection and transmission directions [S1, unofficial]. Calculate the length of the light path for each ray [S1, unofficial]. Apply the Phong reflection model and Cook–Torrance reflection model to express material quality [S1, unofficial].
- **Pitfall**: Hidden surfaces must be explicitly removed to avoid incorrect holographic fringe generation [S1, unofficial].

### Color Holovideo via Additive Primaries
- **Definition**: Production of full-color holographic images by computing three separate fringes for additive primary colors (red, green, blue) accounting for different wavelengths, and modulating three separate laser beams [S2].
- **Steps**: 1. Compute three separate fringes, one for each additive primary color (red, green, blue), considering their specific wavelengths [S2]. 2. Use each fringe to modulate a separate beam of light corresponding to that primary color [S2].

### Off-axis interferometry for complex field retrieval
- **Definition**: A technique to measure the complex light field (amplitude and phase) at the output facet of a CGVH by interfering the signal with a tilted reference wave, allowing characterization of mode sorting quality [S3, unofficial].
- **Steps**: Tilt the reference wave such that interference fringes have a period of about 3 pixels [S3, unofficial]. Capture the intensity image (interferogram) [S3, unofficial]. Compute the Fast Fourier Transform (FFT) of the intensity image [S3, unofficial]. Crop a 60x60 pixel region around one sideband in the frequency domain [S3, unofficial]. Compute the inverse FFT of the cropped sideband to obtain the complex field [S3, unofficial]. Apply corrections using a Nelder-Mead optimizer to maximize the overlap integral between the measured field (at 0° AOI) and the target mode (e.g., HG1,1) [S3, unofficial]. The seven optimized parameters are then used to correct all experimentally recorded fields [S3, unofficial].
- **Pitfall**: The retrieved field may show poor overlap with target modes due to: 1) imperfect centering on the pixel grid, 2) small geometric rotation in experimental images, 3) global phase tilt and defocus, and 4) slight differences in mode waist compared to simulation [S3, unofficial].

### Back Propagation
- **Steps**: The apodized aperture is zero-padded to the size of the full hologram to represent the hologram from that specific viewing position [S4]. It is then back-propagated using BL-ASM to reconstruct the hologram for the corresponding view [S4]. To visualize the reconstructed object, the magnitude (square root of the intensity) of the complex wavefield computed by the back propagation is extracted [S4]. This magnitude matches the gamma curves for displays and is stored as a 2D image [S4].

### View-Dependent Holography via Coherent Superposition
- **Definition**: A method to construct a target wave field for multiple viewpoints by coherently superposing wave fields of all viewpoints, where each viewpoint's wave field is encoded with a blazed grating corresponding to its viewing angle [S5].
- **Steps**: Encode the propagation characteristics of the target wave field into the phase via blazed gratings for each viewpoint's viewing angles [S5]. Apply a filtering mechanism (iris) at the Fourier plane to the target spectrum, which acts as a mask allowing only waves corresponding to specific angles to traverse, enabling recording of the wavefront from a particular viewpoint [S5].
- **Formula**: $u_{target}(x, y) = \sum_{i=1}^{n} u_i(x, y) u_{\theta_i, \eta_i}(x, y)$, where $u_{\theta_i, \eta_i}(x, y)$ represents the blazed grating for view angles of $\theta_i, \eta_i$, and $u_i(x, y)$ is the wave field for the $i$th viewpoint [S5].

### Lee method
- **Definition**: A method to encode a phase pattern (hologram) as a binary amplitude hologram, allowing the use of a Digital Micromirror Device (DMD) as a fast phase modulator [S6].
- **Steps**: Encode the phase pattern of the tiled hologram into a binary amplitude pattern suitable for the DMD [S6].

### Ray-based CGH generation
- **Definition**: A method exploiting an intermediate light-ray sampling (RS) plane between the scene and hologram plane. The light field is sampled in the RS plane, Fourier-transformed, and the resulting wavefront is propagated to the hologram plane to simulate the object wave [S7].
- **Steps**: 1. Sample the light field in the RS plane (often as images from different perspectives) [S7]. 2. Fourier-transform these images [S7]. 3. Propagate the wavefront to the hologram plane [S7]. 4. Interfere the object wave with a reference wave [S7]. 5. Record the interference in the hologram plane [S7].
- **Pitfall**: Computational cost can be high for high-resolution holograms. Speed-up solutions include using multiple GPUs or tile segmentation of the hologram [S7].
- **Comparison**: Can be applied to both synthetic and real scenes (via camera arrays). Reflections and occlusion effects are easily taken into account [S7].

### Tensor Holography
- **Definition**: A deep learning-based hologram calculation technique based on ResNet that predicts high-quality RGB holograms with real-time frame rates, taking an RGB image and corresponding depth image as input [S8].
- **Formula**: $H_{RGB} = N_{Hol}\{RGB, d\}$, where $H_{RGB}$ is the predicted RGB hologram, $RGB$ is the input image, and $d$ is the depth image [S8].
- **Parameter**: The stack number of convolutional layers is proportional to the spread of the point spread function of the light wave. The implementation used in the study is a TensorFlow model; it would be faster with TensorRT [S8].
- **Pitfall**: Domain shift problem causes low contrast in reconstructed images because the nature of the data used for training differs from the data to be predicted. To fix domain shift, transfer learning can be used by retraining Tensor Holography on target datasets, but this may require retraining for every new target dataset [S8].
- **Number**: Prediction time per three color channels was about 5 seconds [S8].

### Rainbow Hologram
- **Definition**: A holographic experience produced by restricting the full optical field in a way that matches human perception and practical illumination. The reconstruction is real, but the encoded field is not the complete wavefront for every direction and wavelength [S9, unofficial].
- **Steps**: Encoding: Sacrifices vertical parallax to allow viewing in white light while preserving horizontal parallax and a strong depth impression [S9, unofficial].
- **History**: Developed by Stephen Benton. Made white-light viewable holograms more practical [S9, unofficial].

## Background
Holography was described by Dennis Gabor from a communication-theory viewpoint, showing that hologram construction involves modulation and diffraction operations [S1, unofficial]. Stephen Benton's invention of the rainbow hologram in the late 20th century made white-light viewable holograms practical by trading vertical parallax for viewability, significantly expanding their application in art and security [S9, unofficial]. Computer-Generated Holography (CGH) emerged to compute these interference patterns digitally, linking holography to computer graphics and enabling the synthesis of holograms for virtual scenes [S9, unofficial]. Modern CGH calculation leverages advances in computational power and algorithms to handle the high computational complexity of wavefront superposition, enabling real-time and high-resolution 3D displays [S7].

## Sources
[S1] Holographic display method for volume data by volume rendering, https://www.researchgate.net/publication/330223296_Holographic_display_method_for_volume_data_by_volume_rendering, fetched 2026-10-27 (unofficial)
[S2] Interactive three-dimensional holographic displays, https://doi.org/10.1145/271283.271312, fetched 2026-11-05
[S3] Design and manufacturing of efficient computer-generated volume ..., https://www.researchgate.net/publication/363920430_Design_and_manufacturing_of_efficient_computer-generated_volume_holograms_in_glass, fetched 2026-11-03 (unofficial)
[S4] Three-dimensional rendering of computer-generated holograms acquired from point-clouds on light field displays, https://doi.org/10.1117/12.2237581, fetched 2026-11-04
[S5] Mesh-represented and learning-empowered hologram synthesis for full 3D holographic displays, https://www.nature.com/articles/s41467-026-74557-0, fetched 2026-10-30
[S6] Holographic tomographic volumetric additive manufacturing, https://doi.org/10.1038/s41467-025-56852-4, fetched 2026-10-26
[S7] Recent Advances in the Processing and Rendering Algorithms for Computer-Generated Holography, https://doi.org/10.3390/electronics8050556, fetched 2026-10-26
[S8] Neural-radiance-fields-based holography [Invited], https://doi.org/10.1364/ao.523562, fetched 2026-10-26
[S9] Holography as Encoded Reconstruction, https://archania.org/p/technologies/displays/holography-as-encoded-reconstruction, fetched 2026-10-29 (unofficial)
