#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0.


set -eo pipefail

if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
else
    SUDO=""
fi

echo "=== UR5e (ur_rtde) system dependencies ==="

$SUDO apt-get update

# Network / real-time diagnostic tools.  RTDE talks to the UR controller
# over TCP/IP (ports 30001-30004); a low-latency, jitter-free link keeps
# the 500 Hz servoJ control loop stable.  rt-tests/cyclictest let you
# baseline host latency, ethtool tunes NIC interrupt coalescing, and ping
# verifies the controller is reachable.
$SUDO apt-get install -y \
    rt-tests \
    ethtool \
    iputils-ping

# Build-from-source fallback deps.  ur-rtde on PyPI ships manylinux wheels
# for Linux x86_64, so pip normally installs a binary wheel with no build
# step.  If your Python / glibc combination falls outside the wheel matrix,
# pip falls back to a source build which needs a C++17 toolchain, CMake and
# Boost (ur_rtde links Boost.System / Boost.Thread).
$SUDO apt-get install -y \
    build-essential \
    cmake \
    libboost-all-dev \
    git

echo ""
echo "ur_rtde system deps installed."
echo ""
echo "Next steps (see the UR5e doc for details):"
echo "  1. On the UR teach pendant, enable the RTDE / External Control"
echo "     interface and note the controller IP."
echo "  2. Verify reachability from this host:  ping <robot_ip>"
echo "  3. Optionally baseline real-time latency:  cyclictest -m -p95 -i200"
echo "  4. For an Intel RealSense camera, install librealsense2 (after"
echo "     adding Intel's apt source):"
echo "       sudo apt-get install -y librealsense2-dev librealsense2-utils"
