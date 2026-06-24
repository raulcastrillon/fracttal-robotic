# Hardware Setup Guide

## Raspberry Pi 5

### Enable I2C
```bash
sudo raspi-config nonint do_i2c 0
i2cdetect -y 1  # PCA9685 should appear at 0x40
```

### PCA9685 Wiring
| PCA9685 | Pi 5 |
|---|---|
| VCC | 3.3V (Pin 1) |
| GND | GND (Pin 6) |
| SDA | GPIO 2 (Pin 3) |
| SCL | GPIO 3 (Pin 5) |

- Channel 0 → Pan servo
- Channel 1 → Tilt servo

### WiFi Portal Trigger
| Signal | Pi 5 |
|---|---|
| 3.3V (HIGH) | Pin 11 (GPIO 17) |
| GND | Pin 9 |

## Supported Robots

### Yahboom RaspBot V2
- SSH: `pi@<ip>` / password: `yahboom`
- WiFi: configure with `nmcli`
- Motors: ESP32 sub-controller

### Waveshare RaspRover PT
- 4WD with N20 encoders
- ESP32 sub-controller (PID)
- IMU integrated
- 5MP 160° camera with pan/tilt
