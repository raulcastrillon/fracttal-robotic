# 🤖 FracttalRobotic

**Autonomous Patrol & Inspection Robot Platform**
*by [Fracttal](https://www.fracttal.com/es/) — IoT R&D Division*

[![Status](https://img.shields.io/badge/status-in%20development-blue)]()
[![Platform](https://img.shields.io/badge/platform-Raspberry%20Pi%205-red)]()
[![AI](https://img.shields.io/badge/AI-YOLOv8-green)]()
[![License](https://img.shields.io/badge/license-Proprietary-orange)]()

---

## 📌 Overview

FracttalRobotic integrates autonomous mobile robots with **Fracttal CMMS**, enabling industrial facilities to perform automated patrol, risk detection, and maintenance data collection using AI vision and autonomous navigation.

Runs on **Raspberry Pi 5** for prototyping and scales to **NVIDIA Jetson Orin NX (100 TOPS)** for production on quadruped robots (Unitree Go2 Edu Plus).

---

## 🎯 Key Features

- 📹 **Multi-camera live streaming** — MJPEG over Flask
- 🔥 **AI Risk Detection** — Fire, Smoke, PPE, Falls, Intrusion (YOLOv8)
- 🦾 **Pan/Tilt servo control** — PCA9685 over I2C
- 🗺️ **Visual SLAM** — autonomous mapping without LiDAR *(in development)*
- 🚗 **Autonomous navigation** — ROS2 Nav2 *(in development)*
- 📍 **Patrol waypoints** — define routes, robot patrols automatically *(in development)*
- 🔗 **Fracttal CMMS integration** — auto work orders on risk detection
- 📡 **WiFi captive portal** — field configuration via GPIO trigger
- 🌐 **Enterprise web dashboard** — real-time monitoring

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   FracttalRobotic                    │
├──────────────────────┬──────────────────────────────┤
│  Web Dashboard       │  AI Engine                   │
│  ├── Streaming       │  ├── YOLOv8 Detection        │
│  ├── AI Panel        │  ├── Depth Estimation        │
│  └── Robot Control   │  └── Visual SLAM             │
├──────────────────────┴──────────────────────────────┤
│  Robot Hardware Layer                                │
│  ├── PCA9685 — Servos (I2C)                        │
│  ├── ESP32 / TB6612FNG — Motors + IMU               │
│  ├── HC-SR04 — Ultrasonic                           │
│  └── GPIO 17 — WiFi Portal Trigger                  │
├─────────────────────────────────────────────────────┤
│  Fracttal CMMS API — Work Orders / Alerts           │
└─────────────────────────────────────────────────────┘
```

---

## 🤖 Supported Hardware

| Platform | Status | Notes |
|---|---|---|
| Raspberry Pi 5 (8GB) | ✅ Active | Main prototype |
| Yahboom RaspBot V2 | ✅ Active | Motor testing |
| Waveshare RaspRover PT | 🔄 In Progress | Navigation prototype |
| Unitree Go2 Edu Plus | 🔭 Planned | Production (Jetson Orin NX 100 TOPS) |

---

## 📁 Project Structure

```
fracttal-robotic/
├── fracttalvision.py              # Main Flask app
├── wifi_portal.py                 # Captive WiFi portal
├── fracttalvision.service         # systemd service
├── fracttalvision-portal.service  # systemd portal service
├── cameras_config.json            # Camera config
├── fracttal_config.json           # Fracttal API config
├── smtp_config.json               # Email alerts config
├── static/                        # Web assets
├── docs/                          # Documentation
│   ├── hardware_setup.md
│   ├── api_reference.md
│   └── roadmap.md
└── scripts/
    └── install.sh
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/raulcastrillon/fracttal-robotic.git
cd fracttal-robotic

pip install flask opencv-python ultralytics \
            adafruit-circuitpython-pca9685 \
            adafruit-circuitpython-busdevice \
            lgpio requests --break-system-packages

sudo apt install -y dnsmasq i2c-tools
sudo raspi-config nonint do_i2c 0

python3 fracttalvision.py
# Dashboard: http://<raspberry-ip>:5000
```

---

## 🗺️ Roadmap

| Phase | Status | Milestone |
|---|---|---|
| Phase 1 — FracttalVision Core | ✅ Done | Dashboard + AI + Fracttal API |
| Phase 2 — Robot Base | 🔄 In Progress | Motors + Sensors + WiFi Portal |
| Phase 3 — Autonomous Navigation | 📋 To Do | SLAM + Nav2 + Patrol |
| Phase 4 — AI on Robot | 📋 To Do | Detection during patrol |
| Phase 5 — Jetson + Go2 | 🔭 Backlog | Production deployment |

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

**Branch convention:**
- `main` — stable releases
- `develop` — integration branch
- `feature/xxx` — new features
- `fix/xxx` — bug fixes
- `experiment/xxx` — experimental

---

## 👤 Author

**Raúl Castrillón** — IoT R&D Lead @ Fracttal
[@raulcastrillon](https://github.com/raulcastrillon)

## 📄 License

Proprietary © 2026 [Fracttal](https://www.fracttal.com/es/). All rights reserved.
