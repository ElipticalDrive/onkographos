# Remote Rendering Client/Server Architecture

Also called: Remote Rendering, Client/Server Volume Rendering

## Overview
Remote Rendering Client/Server Architecture is a distributed visualization approach where all computations are performed at a visualization server, which sends the resulting image to the client [S1, unofficial]. It solves the problem of limited local hardware or data size by offloading volume rendering to a dedicated server, allowing the client to be a lightweight, platform-independent device (e.g., a Java applet or thin client) [S3, unofficial]. Unlike 3D visualization publishing, which sends intermediate geometry (like iso-surfaces) to the client for local rendering, this method transmits only final composited RGB images, ensuring the client has no 3D rendering requirements but requiring a full network round-trip for every visual update [S1, S3, unofficial].

## How it works
The architecture strictly separates the volume rendering engine into two distinct parts: a server component that owns the data and renderers, and a client component that manages user interaction and display [S2][S4, unofficial]. The communication between them is transparent to the user, providing an identical API to a local rendering engine [S2].

### Inputs and Outputs
*   **Inputs:** User interaction events (viewpoint changes, parameter adjustments) from the client; volume data and rendering parameters stored on the server [S2][S3, unofficial].
*   **Outputs:** Final composited RGB images sent from the server to the client for display; serialized results of server-side operations sent back to the client [S2][S3, unofficial].

### Data Structures
The architecture relies on a generic communication layer that serializes function calls and results [S2].
*   **Client Side:** Maintains a local API proxy that transparently encodes function calls and sends them over the network [S2].
*   **Server Side:** Receives the serialized command, deserializes it, and executes the corresponding method on the local rendering engine (e.g., updating scene elements, triggering a ray-caster) [S2].
*   **Result Transmission:** The result of a rendering operation is stored in a server-side buffer and serialized into binary data to be sent back to the client [S2].

### Steps
1.  **Connection Establishment:** The client establishes a network connection to the remote server [S4, unofficial]. The communication protocol is configurable, supporting TCP/IP, InfiniBand, or shared memory to avoid network latency on the same physical machine [S4, unofficial].
2.  **Command Encoding:** The client captures user input (e.g., a change in camera viewpoint or transfer function) and transparently encodes the function call [S2].
3.  **Transmission:** The client sends the encoded command over the network to the server [S2].
4.  **Server Execution:** The server receives the command, interprets it, and executes the corresponding calls (reading/modifying scene elements, assigning data files/renderers, or rendering requests) [S2].
5.  **Result Serialization:** The server captures the output of the operation. If the operation was a render request, the resulting image is stored in a buffer and serialized into binary data [S2].
6.  **Result Transmission:** The server sends the serialized binary data back to the client [S2].
7.  **Client Display:** The client receives the binary data, deserializes it, and uses it as if computing was done locally, either providing the binary image data directly to the user or rendering it to an OpenGL context [S2].

### Parameters
*   **Network Protocol:** Configurable. Common implementations use TCP/IP for reliability, but InfiniBand or shared memory can be used to bypass network latency in specific deployment scenarios [S4, unofficial].
*   **Image Compression:** Optional. JPEG compression can be applied to transient images to reduce bandwidth usage, offsetting the latency of full round-trips [S3, unofficial].

### Edge Cases and Pitfalls
*   **Latency Sensitivity:** Even the smallest change in parameters (e.g., viewpoint) requires computational resources at the server and leads to retransmission of a whole visualization image, making it unsuited for interactive data exploration unless special rendering hardware and fast networks are available [S1, unofficial].
*   **Client Resource Limits:** Client memory and computational resources limit the complexity of the visualization and interactive ability [S1, unofficial].
*   **Pipeline Depth:** Interactions requiring changes at stages deeper within the visualization pipeline (executed at the server) impose delays and require sufficient server resources [S1, unofficial].
*   **Network Overhead:** Network overhead is considered acceptable because the target use cases involve either low-performance workstations or very large data volumes [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_command(cmd_type, args):
    """Serializes a function call into a network-ready string."""
    return f"{cmd_type}:{args}"

def decode_command(data):
    """Deserializes a network string back into command type and arguments."""
    parts = data.split(":", 1)
    return parts[0], parts[1] if len(parts) > 1 else ""

def send_over_network(data):
    """Simulates synchronous network transmission."""
    return data

def receive_from_network():
    """Simulates synchronous network reception."""
    return "render:{"params":"default"}"

def serialize_image(image_data):
    """Converts rendered image buffer to binary string for transmission."""
    return f"image:{image_data}"

def deserialize_image(serialized):
    """Extracts image data from serialized network payload."""
    return serialized.split(":", 1)[1]

class RemoteClient:
    def __init__(self, server_address, protocol="TCP"):
        self.server_address = server_address
        self.protocol = protocol

    def set_viewpoint(self, camera_pose):
        """Encodes and sends viewpoint update to server."""
        cmd = encode_command("set_viewpoint", camera_pose)
        send_over_network(cmd)
        return receive_from_network()

    def render(self, params):
        """Encodes render request, receives, deserializes, and displays image."""
        cmd = encode_command("render", params)
        send_over_network(cmd)
        response = receive_from_network()
        image = deserialize_image(response)
        display_image(image)

class RemoteServer:
    def __init__(self, volume_data, renderer):
        self.volume_data = volume_data
        self.renderer = renderer
        self.scene = {"camera": None, "params": None}

    def handle_command(self, command_str):
        """Deserializes command, executes rendering, and serializes result."""
        cmd_type, args = decode_command(command_str)
        if cmd_type == "set_viewpoint":
            self.scene["camera"] = args
            return self._render()
        elif cmd_type == "render":
            if args:
                self.scene["params"] = args
            return self._render()
        else:
            raise ValueError(f"Unknown command: {cmd_type}")

    def _render(self):
        """Executes server-side rendering and serializes output."""
        image_data = self.renderer.render(self.scene, self.volume_data)
        return serialize_image(image_data)

def display_image(image):
    """Renders received image data to local OpenGL context or UI."""
    pass
```

## Subtopics

### [Asynchronous UDP Client-Server Volume Rendering](8490-asynchronous-udp-client-server-volume-rendering.md)
Asynchronous UDP Client-Server Volume Rendering is a distributed rendering architecture where volume rendering is performed on a separate server PC and images are transferred via UDP/IP to a client, allowing asynchronous updates and scalability. It distinguishes itself from synchronous request/acknowledge cycles by decoupling visualization parameter updates from the rendering pipeline, enabling the server to ignore incoming packets during active rendering and only process the youngest message upon completion of an image pair. This approach minimizes protocol overhead and leverages continuous image transmission for idempotent updates, making it suitable for low-latency, high-throughput environments where occasional packet loss is tolerable.

### [GPU Cluster Sort-last Rendering with MPI](9380-gpu-cluster-sort-last-rendering-with-mpi.md)
This method implements distributed volume rendering on GPU clusters by separating client and server roles, where thin clients handle user input and image viewing via TCP/IP, while server nodes perform rendering and synchronization using Message Passing Interface (MPI). It builds on [Remote Rendering Client/Server Architecture](8196-remote-rendering-client-server-architecture.md) by assigning server nodes to own renderers and clients to handle I/O. It differs from [Asynchronous UDP Client-Server Volume Rendering](8490-asynchronous-udp-client-server-volume-rendering.md) by using synchronous MPI for server-to-server communication instead of asynchronous UDP streams [G].

### [Stateless Parallel Volume Rendering Communication Protocol](21789-stateless-parallel-volume-rendering-communication-protocol.md)
The Stateless Parallel Volume Rendering Communication Protocol is a distributed architecture for real-time photorealistic volume rendering that uses a stateless, best-effort computing paradigm to bypass synchronization bottlenecks. Processing nodes hold full volume copies in GPU memory and synchronize via multicast control packets, while streaming rendered Compute Segments (CS) via unicast to integration nodes, prioritizing low-latency LAN throughput and fault tolerance over strict delivery guarantees.

### Interactive Remote Visualization Architecture
A client-server architecture for remote volume visualization where Volumetric Depth Images (VDIs) are generated on a server, streamed to a client, and rendered locally to bypass network latency for small viewpoint changes [S5]. The client sends the camera pose to the server upon viewpoint change [S5]. The server generates a VDI; before transmission, it reads the most recent camera pose from the network [S5]. If the pose differs from the previous VDI's pose or if the data changed, a new VDI is generated [S5]. The networking library used is ZeroMQ [S5]. Performance comparisons show that for a $512 \times 512$ resolution with $N_S=20$ samples, the Engine dataset achieves 28 fps (at $10^\circ$ and $20^\circ$) and 27 fps (at $40^\circ$), while the Kingsnake dataset achieves 31 fps (at $10^\circ$ and $20^\circ$) and 30 fps (at $40^\circ$) [S5].

## Operating characteristics
*   **Time Complexity:** Rendering time is dominated by the server-side computation (e.g., ray casting) [S2]. The architecture uses asynchronous operations that immediately return without waiting for computation to finish, relying on callbacks or event handlers for completion rather than adding a fixed blocking overhead per frame [S2]. For a 128x256x256 volume rendered to a 512x512 image using a 3D texture GPU renderer, the remote configuration over a 100Mbit/s network took 557.12 ms [S2].
*   **Memory Complexity:** The server holds the volume data and rendering state, though distributed variants allow worker nodes to load only their assigned leaf nodes or bricks rather than the entire dataset [S4, unofficial]. The client maintains a lightweight UI and receives final composited RGB images for display, often rendering them directly to an OpenGL context [S2][S3, unofficial].
*   **Measured Performance:** Interactive visualization of large AMR data sets was achieved at several frames per second under the latency and bandwidth constraints of a consumer-level DSL Internet connection [S3, unofficial].
*   **Strengths:**
    *   **Platform Independence:** The client can be implemented in a platform-independent way (e.g., Java applet) because it has no 3D rendering requirements [S3, unofficial].
    *   **Centralized Data:** Data is stored centrally, avoiding the need to distribute large datasets to multiple workstations [S2].
    *   **Hardware Utilization:** Allows the use of high-end graphics hardware available at supercomputing centers for rendering [S3, unofficial].
*   **Limitations:**
    *   **Interactivity:** Requires a full round-trip for each update, making it less interactive than client-side rendering or geometry publishing [S3, unofficial].
    *   **Network Dependency:** Performance is heavily dependent on network bandwidth and latency [S3, unofficial]. Slow networks require compression (e.g., JPEG), which may reduce image quality [S3, unofficial].
    *   **Scalability:** While suitable for single-server setups, scaling to multiple servers requires additional architecture (e.g., sort-last parallel rendering) [S4, unofficial].
*   **When to Use:** Ideal for scenarios where clients have low-performance workstations, data sets are too large for local storage, or centralized data management is required [S2][S3, unofficial].
*   **When Not to Use:** Unsuitable for highly interactive exploration requiring immediate feedback for small parameter changes, unless high-end server hardware and fast networks are available [S1, unofficial].

## Background
The concept of remote visualization was realized early in the development of networked visualization systems, with three major approaches identified: 2D visualization publishing, 3D visualization publishing, and visualization software publishing [S1, unofficial]. The Remote Rendering Client/Server Architecture aligns with the "2D visualization publishing" and "thin client" approaches, where computations are performed on the server and results are sent to the client [S1, S3, unofficial]. It was developed to address the limitations of local rendering for large datasets, such as those from the Visible Human project, and to leverage high-end hardware in supercomputing centers [S2][S3, unofficial]. The architecture is used in systems like the VRE volume rendering engine and distributed rendering frameworks for HPC clusters [S2][S4, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S2] The VRE volume rendering engine, https://doi.org/10.1145/1925059.1925072, fetched 2026-11-05
[S3] Remote Interactive Direct Volume Rendering of AMR Data, https://www.osti.gov/servlets/purl/799586, fetched 2026-10-26 (unofficial)
[S4] A SOFTWARE ARCHITECTURE FOR DISTRIBUTED VOLUME RENDERING ON ... - Actapress, https://actapress.com/Abstract.aspx?paperId=454770, fetched 2026-10-27 (unofficial)
[S5] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
