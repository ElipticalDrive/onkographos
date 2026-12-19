# Asynchronous UDP Client-Server Volume Rendering

Also called: Visapult Implementation Using Unreliable Transport, Visapult UDP Implementation

## Overview
Asynchronous UDP Client-Server Volume Rendering is a distributed rendering architecture where volume rendering is performed on a separate server PC and images are transferred via UDP/IP to a client, allowing asynchronous updates and scalability [S1, unofficial]. It distinguishes itself from synchronous request/acknowledge cycles by decoupling visualization parameter updates from the rendering pipeline, enabling the server to ignore incoming packets during active rendering and only process the youngest message upon completion of an image pair [S1, unofficial]. This approach minimizes protocol overhead and leverages continuous image transmission for idempotent updates, making it suitable for low-latency, high-throughput environments where occasional packet loss is tolerable [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Visualization parameters (viewpoint, transparency) from the client; volume data from the simulation code (e.g., Cactus) or static data source [S1, S2, unofficial].
*   **Outputs:** Rendered image pairs (left/right eye for stereo) sent to the client display [S1, unofficial].

**Data Structures:**
The core data structure is the UDP packet, which contains a 20-byte header and a variable-length payload [S2, unofficial]. The header allows the receiver to place the payload into the correct location in the destination array independently of other packets [S2, unofficial].

*   **UDP Packet Header (20 bytes):**
    *   `x-origin` (32-bit int): Global offset in grid coordinates with respect to the global data dimensions of the origin of the domain decomposed block [S2, unofficial].
    *   `y-origin` (32-bit int): Global offset in grid coordinates with respect to the global data dimensions of the origin of the domain decomposed block [S2, unofficial].
    *   `x-dim` (32-bit int): Local x-dimension of the domain decomposed chunk, used to control wrap-around [S2, unofficial].
    *   `y-dim` (32-bit int): Local y-dimension of the domain decomposed chunk, used to control wrap-around [S2, unofficial].
    *   `localindex` (32-bit int): Offset in cells from the start of the local domain decomposed block in the data source [S2, unofficial].
*   **Message Payload:**
    *   Size: 44–1480 bytes (11–370 words) [S2, unofficial].
    *   Content: Rendered image data (pixels) [S2, unofficial].

**Numbered Steps:**

1.  **Initialization:**
    *   The client establishes a network connection to the server [S1, unofficial].
    *   The server initializes the rendering engine [S1, unofficial].
    *   If integrating with a simulation code (e.g., Cactus), a custom "thorn" (AlphaThorns/ShmServ) buffers data in shared memory staging areas created at startup [S2, unofficial].
    *   Background worker processes (NetWorkers) are spawned at startup [S2, unofficial].
    *   At least one NetWorker is spawned per Network Interface Card (NIC) [S2, unofficial].
    *   On larger SMPs, multiple NetWorkers per NIC are spawned to maximize NIC utilization [S2, unofficial].
    *   NetWorkers are assigned dedicated CPUs to avoid interfering with the primary simulation code’s scheduling and execution [S2, unofficial].
    *   NetWorkers are implemented as processes, not threads, to avoid performance problems and scheduling overhead associated with poor vendor implementations of pthreads [S2, unofficial].

2.  **Client Interaction (Asynchronous Update):**
    *   The user changes visualization parameters (e.g., viewpoint, transparency) [S1, unofficial].
    *   The client sends an update-request message to the server via UDP/IP [S1, unofficial].
    *   The client continues to display the current image while waiting for the new render [S1, unofficial].

3.  **Server Rendering Loop:**
    *   The server continuously renders images and does not wait for all packets of a given frame to arrive before rendering [S2, unofficial].
    *   During the active rendering of an image pair, the server ignores any incoming update-request packets [S1, unofficial].
    *   Once the image pair is completed, the server processes the youngest received update-request message (if any) and starts a new rendering with the updated parameters [S1, unofficial].

4.  **Data Transmission (Sender Side - NetWorker):**
    *   NetWorkers read data from the shared memory region [S2, unofficial].
    *   NetWorkers construct UDP packets with the header described above and the rendered image payload [S2, unofficial].
    *   NetWorkers send packets over the network [S2, unofficial].
    *   A settable parameter controls the packet rate to prevent oversubscription of resources and minimize packet loss [S2, unofficial].
    *   On Linux systems, performance can be improved using the VETH/Yumo patch for Syskonnect Linux Kernel drivers to enable aggressive interrupt coalescing [S2, unofficial].

5.  **Data Reception (Receiver Side - Client):**
    *   The client receives UDP packets [S2, unofficial].
    *   The client uses the `x-origin`, `y-origin`, `x-dim`, `y-dim`, and `localindex` fields to place the payload into the correct location in the destination display array [S2, unofficial].
    *   The client renders the assembled image [S2, unofficial].
    *   If packets are missing, data from the previous frame is used to "prime" the receive buffer and fill in gaps [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Server Side
class VolumeRenderServer:
    def __init__(self, port=5000):
        self.current_viewpoint = (0.0, 0.0, 0.0)
        self.current_transparency = 0.5
        self.latest_update_request = None
        self.udp_receiver = UDPReceiver(port)
        self.udp_sender = UDPSender()

    def render_loop(self):
        while True:
            # 1. Render image pair continuously; ignore incoming packets during this phase
            image_pair = self.render_volume(self.current_viewpoint, self.current_transparency)
            # 2. Send image pair to client
            self.udp_sender.send(image_pair)
            # 3. After completion, process the youngest received update request
            if self.latest_update_request is not None:
                self.current_viewpoint = self.latest_update_request.viewpoint
                self.current_transparency = self.latest_update_request.transparency
                self.latest_update_request = None

    def process_update_requests(self):
        """Called between frames to collect the youngest update request."""
        while self.udp_receiver.has_packets():
            msg = self.udp_receiver.receive()
            if msg.type == "UPDATE_REQUEST":
                self.latest_update_request = msg

# Client Side
class VolumeRenderClient:
    def __init__(self, port=5000):
        self.display_buffer = []
        self.udp_receiver = UDPReceiver(port)
        self.last_frame_data = None

    def receive_and_display(self):
        while True:
            # 1. Receive packets
            while self.udp_receiver.has_packets():
                packet = self.udp_receiver.receive()
                # 2. Place payload into display buffer using header info
                self.place_payload_in_buffer(
                    packet.payload,
                    packet.x_origin,
                    packet.y_origin,
                    packet.localindex,
                    packet.x_dim,
                    packet.y_dim
                )
            # 3. Handle missing data (gaps) using previous frame
            if self.last_frame_data is not None:
                self.fill_gaps_with_previous_frame(self.display_buffer, self.last_frame_data)
            # 4. Render the assembled image
            self.render_display(self.display_buffer)
            # 5. Save current state for next frame's gap filling
            self.last_frame_data = list(self.display_buffer)

    def send_update(self, viewpoint, transparency):
        """Send update request to server."""
        msg = UpdateRequest(viewpoint, transparency)
        self.udp_sender.send(msg)

# NetWorker Side (Sender Process)
class NetWorker:
    def __init__(self, nic_index, packet_rate_limit):
        self.nic = nic_index
        self.packet_rate_limit = packet_rate_limit
        self.shared_memory = SharedMemory()
        self.udp_sender = UDPSender(nic=self.nic)

    def run(self):
        while True:
            # 1. Read data from shared memory
            data_chunk = self.shared_memory.read_next_chunk()
            # 2. Construct UDP packet
            packet = UDPPacket(
                x_origin=data_chunk.x_origin,
                y_origin=data_chunk.y_origin,
                x_dim=data_chunk.x_dim,
                y_dim=data_chunk.y_dim,
                localindex=data_chunk.localindex,
                payload=data_chunk.rendered_pixels
            )
            # 3. Send packet with rate limiting
            self.udp_sender.send(packet)
            # 4. Enforce packet rate to prevent oversubscription
            self.enforce_rate_limit(self.packet_rate_limit)

# Helper classes and stubs for self-contained execution
class UDPReceiver:
    def __init__(self, port): self.port = port
    def has_packets(self): return False
    def receive(self): return None

class UDPSender:
    def __init__(self, nic=None): self.nic = nic
    def send(self, data): pass

class UpdateRequest:
    def __init__(self, viewpoint, transparency):
        self.type = "UPDATE_REQUEST"
        self.viewpoint = viewpoint
        self.transparency = transparency

class SharedMemory:
    def read_next_chunk(self): return None

class UDPPacket:
    def __init__(self, x_origin, y_origin, x_dim, y_dim, localindex, payload):
        self.x_origin = x_origin
        self.y_origin = y_origin
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.localindex = localindex
        self.payload = payload

def render_volume(viewpoint, transparency): return []
def place_payload_in_buffer(payload, x_origin, y_origin, localindex, x_dim, y_dim): pass
def fill_gaps_with_previous_frame(buffer, last_frame): pass
def render_display(buffer): pass
def enforce_rate_limit(rate): pass
```

**Parameters:**
*   **Packet Rate:** Settable parameter to prevent oversubscription of resources and minimize packet loss [S2, unofficial].
*   **NIC Count:** At least one NetWorker per NIC; multiple NetWorkers per NIC on larger SMPs [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Packet Loss:** Handled by using data from the previous frame to "prime" the receive buffer and fill in gaps [S2, unofficial].
*   **Scheduling Overhead:** NetWorkers are implemented as processes, not threads, to avoid performance problems and scheduling overhead associated with poor vendor implementations of pthreads [S2, unofficial].
*   **Network Bottlenecks:** On systems like SP2, channeling IP traffic through an internal network gateway resulted in low throughput (~300 Megabits/sec) due to inefficient use of the internal packet format [S2, unofficial].
*   **System Disruption:** Aggressive packet blasting can disrupt internal components (GPFS, batch scheduler, login) on some systems (e.g., SP2) [S2, unofficial].
*   **Multibuffering:** Contemplated but deemed unnecessary due to the slow rate of evolution of the data in the target application [S2, unofficial].

## Subtopics

### [Multi-Frame Rate Volume Rendering](11326-multi-frame-rate-volume-rendering.md)
Multi-frame rate volume rendering is an asynchronous parallel rendering technique that distributes workload across multiple GPUs to balance high frame rates with high visual quality. A fast display GPU handles user input and low-latency feedback, while one or more backend GPUs asynchronously compute high-quality views. It distinguishes itself from earlier multi-frame rate systems by using layered image warping to preserve motion parallax and enable view-dependent lighting for transparent volumetric structures, rather than reconstructing the scene as a single surface.

## Operating characteristics
*   **Time Complexity:** Rendering time is determined by the volume rendering algorithm on the server [S1, unofficial]. Network latency is minimized by using UDP and asynchronous updates [S2, unofficial]. The client displays the current image while waiting for updates, providing perceived low latency [S1, unofficial].
*   **Memory Complexity:** Depends on the size of the volume data and the render buffer [G]. Shared memory is used for staging data between the simulation code and NetWorkers [S2, unofficial].
*   **Measured Performance:**
    *   On dual-CPU x86 Linux hosts with GigE NICs: ~560 Megabits/sec [S2, unofficial].
    *   With VETH/Yumo patch for Syskonnect Linux Kernel drivers: 970 Megabits/sec per NIC [S2, unofficial].
    *   On SP2 with dedicated GigE NICs: 520 Megabits/sec per node with a single NetWorker, and 760 Megabits/sec per node with 4 or more NetWorker processes [S2, unofficial].
    *   On SP2 with internal gateway: ~300 Megabits/sec [S2, unofficial].
*   **Scaling:** Scales with the number of NetWorkers and NICs [S2, unofficial]. Multiple NetWorkers per NIC are required to maximize GigE NIC utilization on larger SMPs [S2, unofficial].
*   **Strengths:** Low latency, high throughput, asynchronous updates allow continuous interaction, scalable across multiple machines [S1, S2, unofficial].
*   **Limitations:** Unreliable transport (UDP) requires handling of packet loss [S1, unofficial]; performance can be limited by network infrastructure (e.g., internal gateways, interrupt coalescing) [S2, unofficial]; requires careful tuning of packet rates and NetWorker counts [S2, unofficial].
*   **When to Use:** Suitable for distributed visualization in virtual environments, remote monitoring of executing codes, and scenarios where low latency and high throughput are critical, and occasional packet loss is acceptable [S1, S2, unofficial].
*   **When Not to Use:** Not suitable for applications requiring guaranteed delivery of every packet or where data changes rapidly and missing packets cause significant visual artifacts (though single-buffering was sufficient for slow-evolving data) [S2, unofficial].

## Background
The Asynchronous UDP Client-Server Volume Rendering architecture was developed as part of the Visapult project and integrated with the Cactus code framework [S2, unofficial]. It was discussed in the context of the SC01 Bandwidth Challenge [S2, unofficial]. The approach was designed to provide flexible coupling between Java-based virtual environment components and C++-based volume rendering engines, while ensuring that rendering delays do not impair user interaction [S1, unofficial]. It builds on previous experiences in distributed visualization [S1, unofficial] and addresses the need for ultra-high performance distributed visualization using connectionless protocols [S2, unofficial].

## Sources
[S1] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
[S2] Cactus and Visapult: A case study of ultra-high performance distributed visualization using connectionless protocols, https://digital.library.unt.edu/ark:/67531/metadc739063/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
