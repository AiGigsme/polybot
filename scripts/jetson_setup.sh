#!/usr/bin/env bash
# Polybot Jetson bring-up: Jetson Orin Nano 8GB dev kit (aarch64 Linux).
#
# Run ON the Jetson, from the polybot/ directory:
#     ./scripts/jetson_setup.sh
#
# Idempotent: safe to re-run. Installs build deps via apt (needs sudo +
# network), installs rustup if missing, writes serial udev rules, brings
# up can0 if the carrier exposes it, builds polybot with
# onnx,serial,can features, and runs a no-hardware smoke test.
# It does NOT touch power modes (nvpmodel/jetson_clocks are printed as
# hints only) and does not reflash or repartition anything.
set -euo pipefail

echo "=== Polybot Jetson setup ==="
uname -a
if [ -r /etc/nv_tegra_release ]; then head -1 /etc/nv_tegra_release; fi
free -h | head -2
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT 2>/dev/null | head -20 || df -h /
if [ "$(uname -m)" != "aarch64" ]; then
  echo "WARNING: arch is $(uname -m), expected aarch64 (Jetson). Continuing anyway."
fi

echo "--- apt dependencies ---"
sudo apt-get update
sudo apt-get install -y \
  build-essential pkg-config libudev-dev libssl-dev \
  can-utils i2c-tools v4l-utils git curl

echo "--- Rust (rustup) ---"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
rustc --version
cargo --version

echo "--- serial permissions (USB-TTL adapters: CH340 / CP210x / FTDI) ---"
sudo tee /etc/udev/rules.d/99-polybot-serial.rules >/dev/null <<'EOF'
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", MODE="0660", GROUP="dialout", TAG+="systemd"
SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", MODE="0660", GROUP="dialout", TAG+="systemd"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", MODE="0660", GROUP="dialout", TAG+="systemd"
EOF
sudo udevadm control --reload-rules || true
sudo usermod -aG dialout "$USER" || true
echo "(dialout group applies after re-login; udev rules apply on next plug-in)"

echo "--- CAN (only if this carrier exposes can0) ---"
sudo modprobe can can_raw 2>/dev/null || true
if ip link show can0 >/dev/null 2>&1; then
  sudo ip link set can0 up type can bitrate 500000 || \
    echo "could not bring up can0 (needs a CAN transceiver on the header)"
  ip -br link show can0 || true
else
  echo "no can0 on this carrier (normal for USB-CAN setups; build still fine)"
fi

echo "--- ONNX Runtime (JetPack libstdc++ is too old for ort's prebuilt binaries) ---"
# ort rc15's prebuilt aarch64 binaries need GLIBCXX >= 3.4.31 (GCC 13);
# JetPack 6 / Ubuntu 22.04 ships 3.4.30. Microsoft's official 1.31.0
# aarch64 build needs only <= 3.4.22, so install it system-wide and
# dynamic-link against it (ORT_PREFER_DYNAMIC_LINK=1).
ORT_DIR="$HOME/onnxruntime-linux-aarch64-1.31.0"
if [ ! -d "$ORT_DIR" ]; then
  curl -L -o /tmp/onnxruntime.tgz \
    https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-aarch64-1.31.0.tgz
  tar xzf /tmp/onnxruntime.tgz -C "$HOME"
fi
sudo cp "$ORT_DIR"/lib/libonnxruntime.so* /usr/local/lib/
sudo ldconfig
export ORT_LIB_LOCATION="$ORT_DIR/lib"
export ORT_PREFER_DYNAMIC_LINK=1
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"  # 8 GB RAM: gentler link parallelism

echo "--- build polybot (onnx,serial,can) ---"
cargo build --release --features onnx,serial,can

echo "--- smoke test (no hardware needed) ---"
./target/release/polybot --version
./target/release/polybot world --mode rolling --goal blue | tail -2
ls -l /dev/ttyUSB* /dev/ttyACM* /dev/i2c-* 2>/dev/null || echo "no serial/i2c devices yet (expected until stepper/servo hardware is plugged in)"

echo "--- realtime hints (apply manually when a HAL is wired) ---"
echo "  sudo nvpmodel -m 0        # max performance mode (Orin Nano)"
echo "  sudo jetson_clocks        # lock clocks (heat! watch thermals)"
echo "  taskset -c 2 chrt -f 80 ./target/release/polybot ...   # SCHED_FIFO pin when ready"

echo "=== done. Please paste back: versions above + result of the smoke test. ==="
