# Stateless Parallel Volume Rendering Communication Protocol

Also called: Parallel Volume Rendering Communication Protocol

## Overview
The Stateless Parallel Volume Rendering Communication Protocol is a distributed architecture for real-time photorealistic volume rendering that uses a stateless, best-effort computing paradigm to bypass synchronization bottlenecks [S1, unofficial]. Processing nodes hold full volume copies in GPU memory and synchronize via multicast control packets, while streaming rendered Compute Segments (CS) via unicast to integration nodes, prioritizing low-latency LAN throughput and fault tolerance over strict delivery guarantees [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: Input variables (state variables) from an input device, captured with timestamps; network topology and node role assignments [S1, unofficial].
- **Outputs**: A distributed multimedia stream of rendered frames, segmented into Compute Segments (CS), visualized on a multi-screen system [S1, unofficial].

### Data Structures
The protocol defines two primary datagram structures: Control Information and Output Information [S1, unofficial].

**1. Control Datagram Structure**
Used for communication from the Administrator to Processors [S1, unofficial].
- **IPv6 Header + Options**: Standard IPv6 header; destination address is the multicast group of all Processing Nodes [S1, unofficial].
- **UDP Header**: Standard UDP header [S1, unofficial].
- **CCM Header (Control Core Message)**:
    - `INPUT VAR TYPE`: Descriptor of the input variables [S1, unofficial].
    - `TIME STAMP`: Timestamp of the input variable capture [S1, unofficial].
    - `CONTROL COUNTER`: Number of control data packets sent [S1, unofficial].
    - `NO VAR COUNTER`: Number of control data packets sent with identical input variables (resets when variables change) [S1, unofficial].
    - `NEXT HEADER`: Indicates the presence of optional headers [S1, unofficial].
- **CCGo Header (Optional, Control Core Go)**:
    - `NODE TYPE`: Indicates if the target is a Processor or Integrator [S1, unofficial].
    - `NODE COUNTER`: Quantity of nodes [S1, unofficial].
    - `NODE INFO`: Type and quantity of node information [S1, unofficial].
    - `NEXT HEADER` [S1, unofficial].
- **CCEo Headers (Optional, Control Core End per Node)**: One per node [S1, unofficial].
    - `ID NODE`: 64-bit least significant bits of the IPv6 address [S1, unofficial].
    - `SEGMENT INFO`: Bit map of Compute Segments (CS) assigned to the Integrator or to be processed by the Processor [S1, unofficial].
    - `NEXT HEADER` [S1, unofficial].
    - `CUERPO`: Input variable data [S1, unofficial].

**2. Output Datagram Structure**
Used for communication from Processors to Integrators [S1, unofficial].
- **IPv6 Header + Options**: Standard IPv6 header; destination address is the unicast IPv6 address of the assigned Integrator Node [S1, unofficial].
- **UDP Header**: Standard UDP header [S1, unofficial].
- **CIGS Header (General System Info)**: General system variable descriptions; repeated in every CS for fault tolerance [S1, unofficial].
- **CIGC Header (General Frame Info)**: General frame information; usually constant across all CS of the same frame [S1, unofficial].
- **CES Header (CS Specific Info)**: CS-specific information [S1, unofficial].
- **CS Data**: The actual rendered pixel data for the Compute Segment [S1, unofficial].

### Compute Segment (CS) Definition
The CS is the minimum unit of transmission and processing, representing a portion of a frame at a specific time [S1, unofficial].
- **Size**: Configurable. For GPU-based Processors, dimensions must be multiples of OpenCL work-group sizes to maximize performance [S1, unofficial].
- **Constraints**: All frames in the output stream must have the same resolution. All CS of the same frame must have the same size [S1, unofficial].
- **Assignment**: A single CS cannot be received by more than one Integrator to ensure non-overlapping segments [S1, unofficial].
- **Payload**: The compressed CS payload size in the UDP datagram is defined as 48 Kbytes [S1, unofficial].

### Node Roles
1. **Administrator Node**: Manages input variables, transmits them to Processors via multicast, and assigns Integrator segments to Processors via control data [S1, unofficial].
2. **Processor Node**: Performs rendering. Holds a full copy of the volume in local GPU memory [S1, unofficial]. Self-assigns tasks if not explicitly assigned by the Administrator [S1, unofficial]. Sends finished work to Integrators via unicast [S1, unofficial].
3. **Integrator Node**: Receives processed tasks, integrates them, and visualizes the scene [S1, unofficial]. Multiple Integrators can exist, each assigned specific non-overlapping image segments [S1, unofficial].

### Execution Steps
1. **Announcement**: Processing nodes announce themselves to the Administrator Node [S1, unofficial].
2. **Control Distribution**: The Administrator Node sends control data (input variables with timestamps) to the multicast group of all Processing Nodes [S1, unofficial]. The transmission interval must be less than the refresh time of the visualizer system to ensure Processors always have work [S1, unofficial].
3. **State Selection**: Each Processing Node receives control information, selects the most recent packet (based on counters), and discards others [S1, unofficial].
4. **Rendering**: The Processing Node performs rendering using the selected state variables [S1, unofficial]. It generates output traffic composed of groups of CS corresponding to each rendered frame [S1, unofficial].
5. **Output Transmission**: Processing Nodes send output via unicast to the respective Integration Nodes as fast as processing or network bandwidth allows [S1, unofficial].
6. **Visualization**: Integration Nodes gather the distributed multimedia transmission stream and visualize it on a multi-screen system [S1, unofficial].

### Formulas
Total latency $T_t$ is the sum of rendering latency $T_s$, network transfer time $T_{BW}$, and network latency $T_n$ [S1, unofficial]. Network latency $T_n$ is the sum of Admin-to-Processor latency $T_{nap}$ and Processor-to-Integrator latency $T_{npi}$ [S1, unofficial]. Transfer time $T_{BW}$ is calculated as $\frac{R_x \times R_y \times B_s}{l_x \times BW}$ [S1, unofficial].
$$T_t = T_s + T_{BW} + T_n = T_s + T_{BW} + T_{npi} + T_{nap}$$
$$T_t = T_s + T_{BW} + T_{nap} = T_s + \frac{R_x \times R_y \times B_s}{l_x \times BW} + T_{nap}$$
Maximum bandwidth usage under Alternate Frame Rendering (AFR) or similar policies is:
$$BW = \frac{R_x \times R_y \times B_s \times R_x \times m}{l}$$
Rendering rate $R$ (FPS) is calculated as:
$$R = \frac{BW \times l}{m \times R_v \times R_v \times B_s}$$
Variables: $T_t$ total latency, $T_s$ rendering latency, $T_{BW}$ transfer time, $T_n$ network latency, $T_{nap}$ admin-to-processor latency, $T_{npi}$ processor-to-integrator latency, $R_x, R_y$ resolution dimensions, $B_s$ bits per pixel, $l_x$ length factor, $BW$ bandwidth, $m$ number of processor nodes, $l$ number of integrator nodes, $R$ rendering rate, $R_v$ resolution dimension, $n$ iterations [S1, unofficial].

### Parameters and Configuration
- **CS Size**: Must be configurable. For GPU-based Processors, dimensions should be multiples of OpenCL work-group sizes [S1, unofficial].
- **Control Packet Interval**: Must be less than the refresh time of the visualizer system [S1, unofficial].
- **Volume Storage**: Each Processing Node holds a complete copy of the volume in video memory [S1, unofficial]. Sending volumes over the network is undesirable due to bandwidth constraints [S1, unofficial].
- **Flow Control**: If Ethernet flow control is enabled, Processing Nodes only process what they can send over the network, reducing energy consumption [S1, unofficial].
- **MTU**: Standard Maximum Transmission Unit size used in experiments, set to 1528 bytes [S1, unofficial].
- **CS Payload Size**: Size of the Compressed Segment (CS) included in the UDP datagram payload, defined as 48 Kbytes [S1, unofficial].
- **n**: Quantity of iterations of the rendering method, measured in MOPS (millions of operations/second) for combined compute power [S1, unofficial].

### Edge Cases and Pitfalls
- **CS Assignment Constraint**: A single CS cannot be received by more than one Integrator [S1, unofficial]. Violating this causes overlapping segments in visualization [S1, unofficial].
- **Network Saturation**: The protocol is tolerant to link saturation [S1, unofficial]. Loss of information does not affect the system because each datagram includes all necessary state information [S1, unofficial].
- **Node Failure**: The protocol tolerates the failure of a processing node and continues working, leveraging the stateless nature and redundant control info [S1, unofficial].
- **Wasted Traffic**: Occurs due to lack of synchronization in asynchronous best-effort models [S1, unofficial]. Processor Nodes send CS segments that arrive late and are discarded by the Integrator Node [S1, unofficial]. Also occurs if Integrator receive buffers are insufficient in size or operate at reduced speed [S1, unofficial].
- **Link Losses**: Occurs when the link is saturated in a medium without flow control [S1, unofficial]. Loss of a frame containing a CS or part of it prevents reconstruction of that CS at the Integrator Node [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Administrator Node Logic
def administrator_loop():
    control_counter = 0
    no_var_counter = 0
    modification_counter = 0
    last_input_vars = None
    
    while True:
        # [G] standard input polling
        input_vars = input()
        # [G] standard clock
        timestamp = time.time()
        
        control_counter += 1
        if input_vars == last_input_vars:
            no_var_counter += 1
        else:
            no_var_counter = 0
            modification_counter += 1
            last_input_vars = input_vars

        ccm_header = {
            "INPUT_VAR_TYPE": str(type(input_vars)),
            "TIME_STAMP": timestamp,
            "CONTROL_COUNTER": control_counter,
            "NO_VAR_COUNTER": no_var_counter,
            "NEXT_HEADER": "CCGo"
        }
        
        # Not given in the sources: policy logic for segment assignment
        integrator_assignments = {}
        cogo_header = {
            "NODE_TYPE": "INTEGRATOR",
            "NODE_COUNTER": len(integrator_assignments),
            "NODE_INFO": integrator_assignments,
            "NEXT_HEADER": "CCEo"
        }
        
        # [G] standard UDP multicast send
        import socket
        sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        sock.sendto(build_control_datagram(ccm_header, cogo_header), ("ff02::1", 5000))

# Processor Node Logic
def processor_loop():
    # [G] standard memory allocation
    volume = allocate_gpu_memory()
    
    current_state = None
    current_packet = None
    
    while True:
        # [G] standard UDP recvfrom
        import socket
        sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_MULTICAST_IF, socket.inet_pton(socket.AF_INET6, "::1"))
        packet_data, addr = sock.recvfrom(65535)
        
        # [G] compares CONTROL_COUNTER and NO_VAR_COUNTER
        packet = parse_control_datagram(packet_data)
        if packet is not None and (current_state is None or packet["CONTROL_COUNTER"] > current_state["CONTROL_COUNTER"]):
            current_state = packet
            input_vars = packet["INPUT_VAR_TYPE"]
            timestamp = packet["TIME_STAMP"]
            
            # Not given in the sources: parsing CCEo SEGMENT INFO
            assigned_cs = parse_segment_info(packet)
            
            # Not given in the sources: core rendering algorithm
            rendered_cs = render_volume(volume, input_vars, timestamp, assigned_cs)
            
            # Not given in the sources: routing logic
            integrator_id = get_integrator_for_cs(assigned_cs)
            # [G] standard UDP unicast send
            sock.sendto(build_output_datagram(rendered_cs), (integrator_id, 5001))

# Integrator Node Logic
def integrator_loop():
    buffer = []
    frame_id = None
    
    while True:
        # [G] standard UDP recvfrom
        import socket
        sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        cs_data, addr = sock.recvfrom(65535)
        cs = parse_output_datagram(cs_data)
        
        buffer.append(cs)
        
        # Not given in the sources: frame completion check
        if len(buffer) == expected_cs_count:
            # Not given in the sources: composition logic
            display_frame(compose(buffer))
            buffer = []
```

## Operating characteristics
- **Time Complexity**: Rendering time depends on the computational complexity of the volume rendering algorithm and the size of the CS [S1, unofficial]. Network latency is minimized by using multicast for control and unicast for output on a LAN [S1, unofficial].
- **Memory Complexity**: High memory usage on Processor nodes, as each holds a full copy of the volume in GPU memory [S1, unofficial]. This avoids network bandwidth consumption for volume transfer [S1, unofficial].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales with the number of Processor and Integrator nodes [S1, unofficial]. Sort First (2D) and Alternate Frame Rendering (AFR) techniques are supported [S1, unofficial]. Sort Last is less suitable due to the system's prioritization of low-latency LAN for output [S1, unofficial].
- **Strengths**: Fault tolerance, energy efficiency (via flow control), low latency, and compatibility with iterative/fault-tolerant rendering methods [S1, unofficial].
- **Limitations**: Relies on UDP (no delivery guarantees), requires sufficient GPU memory on all nodes, and depends on a low-latency LAN for output [S1, unofficial].
- **When to use**: Real-time photorealistic volume rendering in distributed environments where fault tolerance and low latency are prioritized over strict synchronization [S1, unofficial].
- **When not to use**: When strict delivery guarantees or synchronous state management are required, as the protocol relies on connectionless UDP and stateless best-effort computing [S1, unofficial].

## Background
The protocol was proposed in a system for distributed real-time volume rendering, utilizing IPv6, UDP, and Gigabit Ethernet [S1, unofficial]. It is based on the concept of "best-effort" computing, analogous to connectionless IP networks [S1, unofficial]. The system supports Sort First (2D) and Alternate Frame Rendering (AFR) techniques, distinguishing itself from Sort Last (Depth Buffer) rendering which requires composition interaction [S1, unofficial]. The architecture was designed to handle high computational demands by distributing screen segments (CS) across nodes, leveraging the increasing capacity of GPU video memory [S1, unofficial].

## Sources
[S1] Sistema de Comunicación para Renderización Paralela de Volúmenes en Tiempo Real, https://rtyc.utn.edu.ar/index.php/rtyc/article/download/445/302, fetched 2026-10-29 (unofficial)
