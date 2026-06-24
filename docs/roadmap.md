# Project Roadmap

## Phase 1 — FracttalVision Core ✅ DONE
- Multi-camera streaming
- YOLOv8 AI detection (Fire, Smoke, PPE, Falls, Intrusion)
- Fracttal CMMS API integration
- Pan/tilt servo controller
- WiFi captive portal
- Enterprise dashboard

## Phase 2 — Robot Base 🔄 IN PROGRESS
- [ ] Wheel motor control (TB6612FNG / ESP32)
- [ ] Ultrasonic obstacle detection (HC-SR04)
- [ ] IR sensor integration
- [x] WiFi portal with GPIO trigger
- [x] systemd autostart

## Phase 3 — Autonomous Navigation 📋 TO DO
- [ ] Visual Odometry
- [ ] Visual SLAM (RTAB-Map / ORB-SLAM3)
- [ ] ROS2 Nav2 integration
- [ ] Waypoint definition UI
- [ ] Autonomous patrol mode
- [ ] Point-to-point navigation

## Phase 4 — AI on Robot 📋 TO DO
- [ ] YOLOv8 running during patrol
- [ ] Risk geolocation on map
- [ ] Auto work order generation on detection
- [ ] Zone-based event dashboard

## Phase 5 — Jetson + Unitree Go2 🔭 BACKLOG
- [ ] Migrate to NVIDIA Jetson Orin NX
- [ ] TensorRT optimization for YOLOv8
- [ ] Depth Anything V2 integration
- [ ] Unitree Go2 Edu Plus ROS2 integration
- [ ] Advanced Visual SLAM on quadruped
- [ ] Multi-robot coordination
