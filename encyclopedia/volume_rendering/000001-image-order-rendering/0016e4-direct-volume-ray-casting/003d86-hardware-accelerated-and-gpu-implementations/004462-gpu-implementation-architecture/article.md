# GPU Implementation Architecture

Also called: OpenGL/GLSL Volume Rendering Implementation, Renderer IO Inheritance, VolumeTreeRendererCUDA IO Management, resetIO mechanism

## Overview
This article describes two architectural approaches for GPU-accelerated volume rendering: a C++ inheritance-based IO resource management framework for CUDA renderers, and a GLSL-based fragment shader pipeline for spherical harmonic (SH) light transport. The first approach solves the problem of managing heterogeneous input/output resources across a class hierarchy of renderers, ensuring consistency through a non-virtual reset mechanism [S2, unofficial]. The second approach solves the problem of computing complex light-material interactions by performing ray marching in a fragment shader while storing SH coefficients in 3D texture volumes, leveraging Framebuffer Objects (FBOs) and Multiple Render Targets (MRTs) [S1].

## How it works

### Part 1: CUDA Renderer IO Inheritance Architecture
This architecture defines a base class `VolumeTreeRendererCUDA` and derived classes (e.g., `GLVolumeTreeRendererCUDA`) to manage resource binding and unbinding [S2, unofficial].

**Inputs and Outputs:**
- **Input:** `ioSlot` enum values identifying resource types (e.g., `ioColor`, `ioNormal`) [S2, unofficial].
- **Input:** CUDA pointers or OpenGL resources to be bound [S2, unofficial].
- **Output:** Internal state updates in the `_ioRendererID` array and resource bindings [S2, unofficial].

**Data Structures:**
- **`ioSlot` Enum:** Identifies specific IO channels and iterates from `ioSlot::BEGIN` to `ioSlot::END` [S2, unofficial].
- **`_ioRendererID` Array:** A member array indexed by `ioSlot` enum values, storing the renderer ID in the hierarchy [S2, unofficial].
- **Class Template:** `GLVolumeTreeRendererCUDA<VolumeTreeType, VolumeTreeCacheType, ProducerType, SampleShader>` [S2, unofficial].

**Steps:**
1.  **Resource Registration:** Call the public method `setIO_cudaPointer(ioSlot slot, void * p)` [S2, unofficial].
    -   The method first calls `resetIO(slot)` to ensure IO consistency [S2, unofficial].
    -   It then calls the protected `setIO_cudaPointer_NoReset(slot, p)` to bind the resource without triggering a full reset [S2, unofficial].
    -   Finally, it sets `_ioRendererID[slot] = idInHierarchy` [S2, unofficial].
2.  **Consistency Reset:** The non-virtual `resetIO(ioSlot slot)` method in the base class ensures IO consistency [S2, unofficial].
    -   It calls `unplugIO(slot)` [S2, unofficial].
    -   If `slot.isInputOnly()`, it calls `replugIO(slot.getIO(), slot.getOutput())` [S2, unofficial].
    -   If `slot.isOutputOnly()`, it calls `replugIO(slot.getIO(), slot.getInput())` [S2, unofficial].
    -   Otherwise (bidirectional), it calls `unplugIO(slot.getInput())` and `unplugIO(slot.getOutput())` [S2, unofficial].
3.  **Polymorphic Unplug/Replug:** Derived classes implement virtual `unplugIO(ioSlot)` and `replugIO(ioSlot, ioSlot)` to handle specific resource types (e.g., OpenGL resources) [S2, unofficial]. These methods typically call parent class methods like `setIO_cudaGResource_NoReset`, which in turn call `setIO_cudaPointer_NoReset` and `setIO_cudaArray_NoReset` [S2, unofficial].
4.  **Destruction:** The destructor iterates over all `ioSlot` instances [S2, unofficial]. If `_ioRendererID[slot] != 0`, it calls `resetIO(slot)` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VolumeTreeRendererCUDA:
    def resetIO(self, slot):
        self.unplugIO(slot)
        if slot.isInputOnly():
            self.replugIO(slot.getIO(), slot.getOutput())
        elif slot.isOutputOnly():
            self.replugIO(slot.getIO(), slot.getInput())
        else:
            self.unplugIO(slot.getInput())
            self.unplugIO(slot.getOutput())

    def setIO_cudaPointer(self, slot, p):
        self.resetIO(slot)
        self.setIO_cudaPointer_NoReset(slot, p)
        self._ioRendererID[slot] = self.idInHierarchy

    def unplugIO(self, slot):
        pass  # Implemented in derived class [S2, unofficial]

    def replugIO(self, slot_in, slot_out):
        pass  # Implemented in derived class [S2, unofficial]

    def setIO_cudaPointer_NoReset(self, slot, p):
        pass  # Implemented in derived class [S2, unofficial]

class GLVolumeTreeRendererCUDA(VolumeTreeRendererCUDA):
    def unplugIO(self, slot):
        pass  # Implemented in derived class [S2, unofficial]

    def replugIO(self, slot_in, slot_out):
        pass  # Implemented in derived class [S2, unofficial]

    def setIO_cudaGResource_NoReset(self, slot, gl_resource):
        self.setIO_cudaPointer_NoReset(slot, gl_resource)

    def __del__(self):
        for slot in range(ioSlot.BEGIN, ioSlot.END):
            if self._ioRendererID[slot] != 0:
                self.resetIO(slot)
```

**Parameters:**
-   **Template Parameters:** `VolumeTreeType`, `VolumeTreeCacheType`, `ProducerType`, `SampleShader` [S2, unofficial].

### Part 2: GLSL Fragment Shader Ray Marching with SH Coefficients
This implementation performs ray marching in a fragment shader to compute illumination using Spherical Harmonics (SH) [S1].

**Inputs and Outputs:**
-   **Input:** 3D coefficient volumes for SH projections of $L_{mi}$ and $L_{mi}^0$ [S1].
-   **Input:** 2D texture containing normalized cartesian vectors for Monte-Carlo sampling [S1].
-   **Input:** 2D texture containing $Y_{lm}(\vartheta, \phi)$ for sample directions [S1].
-   **Output:** Rendered image slice by slice into 3D coefficient texture [S1].

**Data Structures:**
-   **3D Coefficient Volumes:** Store SH coefficients for $L_{mi}$ and $L_{mi}^0$ [S1].
-   **2D Textures:** Store random samples (normalized cartesian vectors) and $Y_{lm}$ values [S1].

**Steps:**
1.  **Generate SH Coefficient Volumes:** Use Framebuffer Objects (FBOs) with Multiple Render Targets (MRT) to generate the 3D coefficient volumes [S1].
2.  **Ray Marching:** Perform actual ray marching in a fragment shader, rendering slice by slice [S1].
3.  **Sampling:** Generate random samples for Monte-Carlo sampling on the CPU as normalized cartesian vectors and upload them to a 2D texture [S1].
4.  **Direction Evaluation:** Upload $Y_{lm}(\vartheta, \phi)$ for each sample direction to a second 2D texture [S1].
5.  **Illumination Calculation:** Compute illumination at position $\vec{x}$ using the integration equation involving $M$, $L_{mi}$, and $L_i$ [S1].
6.  **Termination:** After a ray is terminated, multiply its contribution with $Y_{lm}(\vartheta_s, \phi_s)$ obtained from the second 2D texture [S1].
7.  **Discarding:** Coefficients for $L_{mi}$ can be discarded after $L_{mi}^0$ has been computed, as they are not accessed during rendering [S1].

**Formulas:**
-   Illumination at $\vec{x}$: The exact integration equation is not provided in the sources, but it involves the material function $M$, $L_{mi}$, and $L_i$ [S1].
-   Approximation: The integration approximation is not physically correct but yields convincing visual results [S1].

**Parameters:**
-   **Samples:** 1250 samples distributed over the hemisphere used in examples [S1].
-   **Data Source:** MERL BRDF library for material function $M$ [S1].

**Pitfalls:**
-   **GLSL Random Numbers:** The GLSL specification describes functionality for generating random numbers, but it was not implemented at the time of the source's writing, necessitating CPU-side generation [S1].
-   **Non-Physical Approximation:** The integration approximation is not physically correct, though it yields convincing results [S1].

## Subtopics

### [In-shader neural network inference](22945-in-shader-neural-network-inference.md)
This method performs neural network inference directly within a GPU shader program to eliminate global memory access overhead, specifically by fusing the hash grid encoding layer into the Multi-Layer Perceptron (MLP) calculation. It differs from standard approaches by managing data locally within threadblocks via shared memory and utilizing GPU tensor cores for acceleration, setting it apart from CPU-based or standard GPU inference pipelines that rely on global memory transfers.

### GPU Direct Volume Rendering with Out-of-Core Paging
Direct volume rendering on GPUs that integrates rays by accumulating gradients across sequential cutting planes of the volume stored as 2D textures, bypassing GPU memory limits by paging data from CPU main memory [S3, unofficial]. It stores the volume out-of-core in CPU main memory, pages the volume data into GPU memory, and accumulates gradients across sequential cutting planes [S3, unofficial]. Medium-sized volumes up to $512^3$ can be viewed at interactive rates [S3, unofficial].

## Operating characteristics
-   **CUDA IO Architecture:** The inheritance-based design allows easy addition of new resource types by modifying only the `ioSlot` class and the rendering kernel [S2, unofficial]. The non-virtual `resetIO` method ensures consistency, relying on virtual `unplugIO` and `replugIO` for polymorphic behavior [S2, unofficial].
-   **GLSL SH Implementation:** Uses FBOs and MRTs for generating coefficient volumes, which may introduce overhead compared to simpler ray casting [S1]. Monte-Carlo sampling on the CPU adds pre-processing time [S1].
-   **Out-of-Core Paging:** Bypasses GPU memory limits, allowing rendering of volumes larger than GPU memory [S3, unofficial].
-   **Performance:** GPU volume rendering is quite fast, permitting medium-sized volumes (up to $512^3$) to be viewed at interactive rates [S3, unofficial]. Earlier octree-based methods reported sub-interactive frame rates for $256^3$ volumes due to octree lookup bottlenecks [S3, unofficial].

## Background
-   **CUDA IO Architecture:** Originated from the GigaVoxels rendering engine development, specifically in the work of J. Jaussaud [S2, unofficial]. The design aims to facilitate interop between CUDA and OpenGL resources [S2, unofficial].
-   **GLSL SH Implementation:** Integrated into a GPU-based volume ray-caster implemented in C++ using OpenGL and GLSL, as described in "Advanced Light Material Interaction for Direct Volume Rendering" [S1].
-   **Out-of-Core Paging:** Addresses the limitation of GPU memory for large volumes, as discussed in "A Survey of Octree Volume Rendering Methods" [S3, unofficial].

## Sources
[S1] Advanced Light Material Interaction for Direct Volume Rendering, https://doi.org/10.2312/vg/vg10/101-108, fetched 2026-10-26
[S2] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
[S3] PDF A Survey of Octree Volume Rendering Methods, https://www.sci.utah.edu/~knolla/octsurvey.pdf, fetched 2026-10-29 (unofficial)
