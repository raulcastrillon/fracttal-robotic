#!/bin/bash
# FracttalRobotic installation script
# Tested on Raspberry Pi 5 with Raspberry Pi OS 64-bit Bookworm

set -e
echo "🤖 Installing FracttalRobotic dependencies..."

# System packages
sudo apt update
sudo apt install -y python3-pip i2c-tools dnsmasq git

# Enable I2C
sudo raspi-config nonint do_i2c 0

# Python packages
pip install flask \
            opencv-python \
            ultralytics \
            adafruit-circuitpython-pca9685 \
            adafruit-circuitpython-busdevice \
            lgpio \
            requests \
            --break-system-packages

# systemd services
sudo cp fracttalvision.service /etc/systemd/system/
sudo cp fracttalvision-portal.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable fracttalvision.service
sudo systemctl enable fracttalvision-portal.service

echo "✅ Installation complete!"
echo "Start with: sudo systemctl start fracttalvision.service"
echo "Dashboard:  http://$(hostname -I | awk '{print $1}'):5000"
