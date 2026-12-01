# Deployment environment for Go2 + standard PiPER (Ubuntu 20.04 / ROS 2 Foxy / Python 3.8).
# Multi-arch base image supports both Jetson ARM64 (linux/arm64) and x86_64 (linux/amd64).
# Runtime policy inference uses ONNX Runtime only; PyTorch is not required.
FROM ros:foxy-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# Refresh the ROS apt signing key in case the base image carries an expired key,
# then install all C++, ROS 2 Foxy, CycloneDDS, and CAN utilities needed to build
# unitree_ros2, go2_hal, state_estimator (MUSE), and the Python runtime venv.
RUN set -eux; \
    if command -v curl >/dev/null 2>&1; then \
        mkdir -p /usr/share/keyrings /etc/apt/trusted.gpg.d; \
        curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
            -o /etc/apt/trusted.gpg.d/ros-archive-keyring.asc; \
        if command -v gpg >/dev/null 2>&1; then \
            gpg --dearmor --yes -o /usr/share/keyrings/ros-archive-keyring.gpg \
                /etc/apt/trusted.gpg.d/ros-archive-keyring.asc; \
        fi; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        can-utils \
        cmake \
        curl \
        git \
        iproute2 \
        iputils-ping \
        libeigen3-dev \
        libgomp1 \
        libyaml-cpp-dev \
        net-tools \
        pkg-config \
        python3-colcon-common-extensions \
        python3-dev \
        python3-empy \
        python3-lark \
        python3-pip \
        python3-venv \
        ros-foxy-class-loader \
        ros-foxy-geometry-msgs \
        ros-foxy-message-filters \
        ros-foxy-nav-msgs \
        ros-foxy-pluginlib \
        ros-foxy-rmw-cyclonedds-cpp \
        ros-foxy-robot-state-publisher \
        ros-foxy-rosbag2-cpp \
        ros-foxy-rosidl-default-generators \
        ros-foxy-rosidl-default-runtime \
        ros-foxy-rosidl-generator-dds-idl \
        ros-foxy-sensor-msgs \
        ros-foxy-std-srvs \
        ros-foxy-tf2-ros \
        ros-foxy-trajectory-msgs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/go2_mobile_manipulator

CMD ["bash"]
