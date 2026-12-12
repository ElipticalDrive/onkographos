# Single Node Multi-GPU/Server Architecture

Also called: Sarton et al. approach, Single node server with multiple GPUs/CPUs (Sarton et al.)

## Overview
This method provides a server-side rendering architecture where a single physical node equipped with multiple CPUs and GPUs handles the storage and computation of large volume datasets, while remote client devices (such as PDAs or mobile devices) act solely as interactive front-ends [S1, unofficial][S2, unofficial]. Unlike [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md) which spans multiple physical machines, this architecture confines all GPUs and CPUs to a single server node [S2, unofficial]. It builds on the Chromium stream-processing framework to unify the rendering power of the local hardware cluster, allowing interactive visualization of models that exceed the capacity of a single workstation [S1, unofficial].

## How it works
The method relies on the Chromium framework to intercept OpenGL commands, serialize them, and dispatch them to local graphics accelerators within a single server node [S1, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Inputs:** Large volume datasets (stored on the server), OpenGL application commands from the client, user interaction parameters (mapping, rendering settings) [S1, unofficial][S3, unofficial].
*   **Outputs:** Compressed image streams sent to the client, final composited images [S1, unofficial][S3, unofficial].

### Data Structures
The system operates on **OpenGL Streams**, defined as ordered sequences of records (OpenGL commands) [S3, unofficial].
*   **Stream Packing:** A serialized encoding of commands and arguments. The encoding incurs almost no wasted space, retains natural argument alignment, and allows groups of opcodes and arguments to be sent in a single network call [S3, unofficial].
*   **State Tracker:** A hierarchical representation of the entire OpenGL state, used to efficiently compute the difference between two graphics contexts [S3, unofficial].
*   **Directed Acyclic Graph (DAG):** Specifies the cluster configuration, where nodes represent computers and edges represent network traffic [S3, unofficial].

### Numbered Steps
1.  **Client Initialization:** The client application loads the Chromium OpenGL shared library on startup via an application launcher. This injects commands into the node’s stream transformer without modifying the application code [S3, unofficial].
2.  **Stream Generation:** The client generates serial OpenGL streams programmatically [S3, unofficial]. User interactions (e.g., rotation, zoom) generate mapping and rendering parameters exchanged over separate TCP socket connections [S1, unofficial].
3.  **Stream Transformation (SPU Chain):** The client loads a Stream Processing Unit (SPU) chain. SPU chains are initialized in back-to-front order, starting with the final SPU [S3, unofficial].
    *   SPUs are dynamically loadable libraries providing the OpenGL interface [S1, unofficial][S3, unofficial].
    *   Each SPU receives an OpenGL dispatch table for the next SPU in its local chain [S3, unofficial].
    *   SPUs support single-inheritance. Functions not implemented by an SPU are obtained from a "parent" SPU (typically a *passthrough SPU* which passes all calls to the next SPU) [S3, unofficial].
    *   At initialization, an SPU returns a list of implemented functions. Passing calls through multiple SPUs incurs no performance overhead because there is no indirection in the function pointer model [S3, unofficial].
4.  **Serialization and Dispatch:** The server node’s serializer consumes the incoming streams. It chooses a stream to "execute" and copies it to the output until the stream becomes "blocked" (via barriers/semaphores). It then performs a context switch to another stream [S3, unofficial].
    *   The hierarchical OpenGL state tracker computes differences between contexts, allowing fine-grained sharing of rendering resources [S3, unofficial].
    *   The serializer dispatches the streams directly to the local graphics accelerators on the single node [S3, unofficial].
5.  **Rendering:** The single server node renders its portion of the scene directly on its local hardware [S1, unofficial].
6.  **Compositing and Readback:** Image buffers are read back from the local GPUs and transmitted to a final compositing server to combine into a final image [S1, unofficial].
    *   For depth compositing, a special SPU may perform the composite in software, as OpenGL stencil buffer compositing is slow on many architectures [S3, unofficial].
7.  **Compression:** The resulting images are compressed using ZLIB or JPEG [S1, unofficial].
8.  **Client Decompression and Display:** The client receives the encoded information over TCP on a wireless link. An uncompress mechanism extracts and renders the raw image [S1, unofficial].

### Formulas and Parameters
*   **Client RAM:** 32 MB of RAM is sufficient for the client application [S1, unofficial]. (Note: One source explicitly states that a device with 32 MB of RAM is enough for implementing the client application, while another passage notes that the technique requires hardware specifications difficult to find in current mobile phones, stating at least a graphic card with 128 MB RAM is necessary for the proposal) [S1, unofficial].
*   **Compression:** ZLIB and JPEG are used for sending images to the client [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SPU:
    def __init__(self, parent=None):
        self.parent = parent
        self.implemented_functions = set()
        self.dispatch_table = {}

    def init(self):
        # At initialization, an SPU must return a list of all functions it implements
        return self.implemented_functions

    def get_function_pointer(self, func_name):
        # SPU passes function call through by returning downstream SPU's function pointer
        if func_name in self.implemented_functions:
            return self.dispatch_table.get(func_name)
        if self.parent:
            return self.parent.get_function_pointer(func_name)
        return None

class PassthroughSPU(SPU):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Passthrough SPU passes all calls to next SPU in chain
        self.implemented_functions = set()

class Stream:
    def __init__(self, commands):
        self.commands = commands
        self.index = 0
        self.blocked = False

    def next_command(self):
        if self.index < len(self.commands):
            cmd = self.commands[self.index]
            self.index += 1
            return cmd
        return None

    def check_block(self, cmd):
        # Streams block/unblock via extensions providing barriers and semaphores
        if cmd.type in ("BARRIER", "SEMAPHORE"):
            self.blocked = True
        return self.blocked

class StateTracker:
    def __init__(self):
        self.current_context = {}

    def compute_difference(self, new_cmd):
        # Hierarchical state tracker computes difference between contexts
        diff = []
        if new_cmd.type == "SET_STATE":
            if new_cmd.key not in self.current_context or self.current_context[new_cmd.key] != new_cmd.value:
                diff.append(new_cmd)
                self.current_context[new_cmd.key] = new_cmd.value
        return diff

class Serializer:
    def __init__(self, streams):
        self.streams = streams
        self.state_tracker = StateTracker()

    def select_stream(self):
        # Chooses a stream to 'execute'
        for stream in self.streams:
            if not stream.blocked:
                return stream
        return None

    def run(self):
        while True:
            current = self.select_stream()
            if not current:
                break
            while not current.blocked:
                cmd = current.next_command()
                if cmd is None:
                    break
                diff = self.state_tracker.compute_difference(cmd)
                # Dispatch to local graphics accelerator
                for d in diff:
                    execute_opengl_call(d)
                if current.check_block(cmd):
                    break
            current = None

def execute_opengl_call(cmd):
    # Simulates dispatching to local hardware
    pass

def initialize_spu_chain():
    # SPU chains initialized in back-to-front order
    render_spu = PassthroughSPU()
    tilesort_spu = PassthroughSPU(parent=render_spu)
    # Each SPU receives dispatch table for next SPU
    tilesort_spu.dispatch_table = render_spu.get_function_pointer
    tilesort_spu.init()
    render_spu.init()
    return tilesort_spu
```

### Edge Cases and Pitfalls
*   **Depth Compositing:** Compositing depth images in OpenGL requires using the stencil buffer, which is quite slow on many architectures. It is beneficial to write a special SPU to perform the composite in software [S3, unofficial].
*   **Bandwidth:** While not explicitly detailed for this specific single-node variant, related architectures (SAGE) note that bandwidth requirements can be extremely high if pixel streams are sent over WAN [S4, unofficial].
*   **Client Hardware:** The client requires minimal resources (32 MB RAM), but the server must handle the full computational load [S1, unofficial].

## Subtopics

### SAGE
A flexible framework that separates rendering from display, making no assumption other than the pixel stream it expects as input, allowing applications to render to a display array with minor changes [S4, unofficial]. It builds a user interface metaphor on the idea of an extended screen extension, giving the idea of a continuous computer screen [S4, unofficial]. It allows multiple clients and broadcasts all changes via message passing, enabling multiple instances of the same application and free movement/resizing of application windows on tiled displays [S4, unofficial]. It supports remote visualization over Wide Area Network (WAN) [S4, unofficial]. OpenGL applications are adapted by adding a pixel read back call at the end of the rendering [S4, unofficial]. A key pitfall is that bandwidth requirements can be extremely high [S4, unofficial]. It is chosen when a continuous multi-display metaphor is required over a single-node cluster, and links to [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Client requires 32 MB RAM [S1, unofficial]. (Note: Conflicting evidence states a graphic card with 128 MB RAM is necessary for the proposal, but explicitly states 32 MB is enough for the client application implementation) [S1, unofficial].
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** The architecture scales by adding more GPUs/CPUs to the single node [S2, unofficial].
*   **Strengths:** Consolidates rendering resources, allows interactive visualization of large models on low-resource clients [S1, unofficial][S2, unofficial].
*   **Limitations:** Limited by the hardware capacity of a single node. Not suitable for datasets that exceed the combined memory/compute of the single server [S2, unofficial].
*   **When to use:** When a single powerful server is available and clients are low-resource mobile devices or PDAs [S1, unofficial].
*   **When not to use:** When the dataset is too large for a single node or when distributed processing across multiple nodes is required for performance [S2, unofficial].

## Background
The approach was presented by Sarton et al. [S2, unofficial]. It is similar to the approach by Lamberti et al. [S1, unofficial], which used the Chromium framework to unify the rendering power of a graphics accelerator cluster for mobile devices. Sarton et al. adapted this to a single node server with multiple GPUs and CPUs [S2, unofficial]. The Chromium framework is described as a stream-processing framework for interactive rendering on clusters, with synchronization primitives (barriers/semaphores) proposed by Igehy et al. and a hierarchical state tracker described by Buck et al. [S3, unofficial].

## Sources
[S1] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S3] Chromium: A Stress-Processing Framework for Interactive Rendering on Clusters, https://digital.library.unt.edu/ark:/67531/metadc741962/?q=parallel volume rendering, fetched 2026-10-29 (unofficial)
[S4] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
