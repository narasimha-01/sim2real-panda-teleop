<div align="center">

# Sim2Real Panda Teleop

*Real-time, vision-based teleoperation for a **7-DOF Franka Emika Panda** arm in **MuJoCo** — engineered with deterministic control, adaptive filtering, and a hardware-ready binary UART protocol.*

![Python](https://img.shields.io/badge/Python-3.10+-111111?style=flat-square&logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-111111?style=flat-square)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20MediaPipe-111111?style=flat-square&logo=opencv&logoColor=white)
![Protocol](https://img.shields.io/badge/Protocol-UART%20%7C%20CRC16--CCITT-111111?style=flat-square)
![Target](https://img.shields.io/badge/Target-MCU%20%2F%20FPGA%20Ready-111111?style=flat-square)

</div>

---

### Overview

Most webcam hand-tracking demos pass raw pixel coordinates straight into a simulator. **Sim2Real Panda Teleop** is built as a **Hardware-in-the-Loop (HIL) testbed** applying the same core discipline used in **VLSI, RTL, and Embedded Systems**:

- **Determinism** — Fixed 21-byte framed binary packets with rolling sequence tracking.
- **Signal Conditioning** — Adaptive **One-Euro Filter** that suppresses jitter at low speeds while keeping fast motion crisp.
- **Fail-Safe Interlocks** — `CRC16-CCITT` error checking and a **150 ms Watchdog Timer** that switches straight to `HOLD / E-STOP` if tracking drops.

---

### Highlights

- **6D DLS Inverse Kinematics** — Damped Least Squares Jacobian IK solver maintaining both position and downward orientation without singularity blow-ups.
- **Hardware-Ready Framing** — Binary UART packet layout ready to drop directly onto an **ESP32**, **STM32**, or **Verilog FPGA** receiver.
- **Unified 1280×720 Interface** — Single OpenCV window combining offscreen MuJoCo 3D rendering, webcam PiP, live telemetry HUD, and interactive camera controls.

---

### Binary Packet Specification

`21 Bytes · Little-Endian`

| Field | Size | Type | Description |
| :--- | :---: | :---: | :--- |
| `HEADER` | 2 B | `bytes` | Sync bytes (`0xAA 0x55`) |
| `SEQ` | 2 B | `uint16` | Rolling packet sequence counter |
| `J1..J7` | 14 B | `7 × int16` | Joint targets in milli-radians (`rad × 1000`) |
| `GRIP` | 1 B | `uint8` | Gripper command (`0` = closed, `255` = open) |
| `CRC16` | 2 B | `uint16` | `CRC16-CCITT` checksum (`0x1021`, init `0xFFFF`) |

---

### Controls

| Input | Action |
| :--- | :--- |
| **Hand movement** | Controls end-effector X, Y, and depth (palm-size scaling) |
| **Thumb + Index pinch** | Opens / closes gripper |
| **Left-click + Drag** | Orbit 3D camera |
| **Scroll wheel** | Zoom in / out |
| **`Q` / `ESC`** | Exit |

---

### Roadmap

- [x] Real-time hand tracking with One-Euro Filter and 6D DLS IK
- [x] Unified 1280×720 MuJoCo + OpenCV HUD with mouse camera controls
- [x] 21-byte binary UART framing, `CRC16-CCITT`, and Watchdog timer
- [ ] Port packet parser, CRC16 checker, and watchdog logic to **Verilog RTL** on FPGA
- [ ] Live serial UART hardware-in-the-loop verification

---

<div align="center">

Built by **Narasimha Lakkimsetty**

</div>
