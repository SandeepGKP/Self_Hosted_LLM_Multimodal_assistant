#!/usr/bin/env bash
# Provision Ubuntu 22.04 LTS GPU Node (NVIDIA Driver 550/560 + CUDA 12.x + Container Toolkit)
set -euo pipefail

DRIVER_VERSION="${DRIVER_VERSION:-550}"

echo "[1/5] Updating Ubuntu 22.04 packages..."
sudo apt-get update && sudo apt-get install -y curl gnupg2 ca-certificates lsb-release jq

echo "[2/5] Installing NVIDIA driver-${DRIVER_VERSION} and CUDA 12.x..."
sudo apt-get install -y "nvidia-driver-${DRIVER_VERSION}" nvidia-utils-"${DRIVER_VERSION}"

if ! command -v nvcc >/dev/null 2>&1; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb
  rm -f cuda-keyring_1.1-1_all.deb
  sudo apt-get update && sudo apt-get install -y cuda-toolkit-12-4
fi

echo "[3/5] Installing NVIDIA Container Toolkit for Docker / containerd..."
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=containerd || true
sudo nvidia-ctk runtime configure --runtime=docker || true

echo "[4/5] Verifying GPU visibility..."
nvidia-smi

echo "[5/5] GPU node setup complete. Label & taint node in Kubernetes with:"
echo "  kubectl label nodes <gpu-node> accelerator=nvidia-gpu"
echo "  kubectl taint nodes <gpu-node> nvidia.com/gpu=present:NoSchedule"
