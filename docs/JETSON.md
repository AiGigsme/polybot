# Polybot on Jetson Orin Nano 8GB (128 GB SSD dev kit)

Target board: **Jetson Orin Nano 8GB Developer Kit with a 128 GB SSD** —
owned. This guide gets Polybot built natively on it (including the
Linux-only CAN transport, which — honest status — has been
**cross-compile-checked for `aarch64-unknown-linux-gnu` from the dev
machine but not yet compiled or run on a real Jetson**; this guide is
that first real run) and smoke-tested without any robot hardware.

## 0. Check what you're booting from

```bash
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT
findmnt /
cat /etc/nv_tegra_release   # JetPack / L4T version line
free -h                     # expect ~7.4 GiB usable (8 GB)
```

128 GB of SSD space is plenty for JetPack + Rust toolchain + ONNX
models + datasets. (If `/` is still the small microSD, moving rootfs to
the NVMe is a JetPack-flashing decision — do that before investing in
build caches; `cargo` target dirs grow to GBs.)

## 1. Get the code onto the Jetson

On the Jetson (repo is public `AiGigsme/polybot` — clone works with no
credentials):

```bash
git clone https://github.com/AiGigsme/polybot.git ~/polybot
```

…or rsync from your main machine (adjust user/host):

```bash
rsync -av --exclude target ./polybot/ <user>@<jetson-ip>:~/polybot/
```

## 2. Automated setup + build + smoke test

On the Jetson, from `~/polybot`:

```bash
chmod +x scripts/jetson_setup.sh
./scripts/jetson_setup.sh
```

The script (idempotent): installs apt deps (incl. `libudev-dev`, which
the `serial` feature needs), installs rustup if missing, adds udev
rules for common USB-TTL adapters (CH340/CP210x/FTDI → `dialout`),
brings up `can0` at 500 kbit/s *if the carrier exposes it*, builds
`--features onnx,serial,can`, and runs the no-hardware smoke test
(version + a simulated blue-block pickup). **Please paste the versions
block + smoke result back** — JetPack version determines which
TensorRT/ONNX Runtime builds we can assume.

## 3. No-hardware validation (do all of these first)

```bash
cargo test --features onnx,serial   # full suite on-device
./target/release/polybot world --mode walking --goal blue --show
printf 'pick up the blue object\nwhat do you see\n' | ./target/release/polybot chat
./target/release/polybot demo --episodes 2 --out /tmp/ds.json
./target/release/polybot learn --dataset /tmp/ds.json --object-x 1.5
```

If the ONNX path is exercised with a model later, remember the
matching JSON-weights path runs anywhere (`mlp:`) — parity between
the two was verified to <3×10⁻⁹ on the dev machine.

## 4. Realtime notes (when a HAL is wired)

```bash
sudo nvpmodel -m 0     # max perf power mode
sudo jetson_clocks     # lock clocks — watch thermals under load
taskset -c 2 chrt -f 80 ./target/release/polybot <cmd>   # SCHED_FIFO on a housekeeping-free core
```

The control loop already deadline-schedules and counts overruns;
`SCHED_FIFO` + pinning is the remaining step to test (M3). Measure
with the loop stats it prints (`mean_infer_ms`, overruns) rather than
assuming.

## 5. First hardware: one servo on the bench (M1)

Cheapest meaningful step, do before assembling any robot:

1. One Feetech STS3215 + USB-TTL adapter (wiring: servo VCC/GND to a
   current-limited supply at the servo's rated voltage — **not** the
   Jetson 5 V rail — TTL TX↔RX crossed, common ground).
2. `ls /dev/ttyUSB*`, set servo ID/baud with Feetech tools if needed
   (default 1 Mbaud).
3. Next coding step on our side: finish `FeetechHal` (status-packet
   parsing so `Hal::read` returns real q/qd/temp), then run
   `polybot calibrate` against the real servo and compare with the
   simulator's planted model (20 ms delay / 60 ms tau defaults).
4. Only then: IMU over I2C (driver = next small piece), arm on the
   bench, standing with support, floor.

CAN (ODrive-class drives) needs a transceiver on the header or a
USB-CAN adapter; the transport code is cross-checked but bench-pending
(verify against `vcan` loopback first: `modprobe vcan; ip link add dev
vcan0 type vcan; ip link set vcan0 up`).

## Troubleshooting

| symptom | likely fix |
|---|---|
| `libudev` pkg-config error building `serial` | `sudo apt install libudev-dev` (setup script does this) |
| link error: undefined `std::__cxx11::basic_string..._M_replace_cold` | ort's prebuilt binaries need GLIBCXX ≥3.4.31 (GCC 13); JetPack 6 ships 3.4.30. The setup script now installs Microsoft's official ORT 1.31.0 aarch64 build (needs ≤3.4.22) to `/usr/local/lib` and builds with `ORT_LIB_LOCATION=… ORT_PREFER_DYNAMIC_LINK=1` — validated on a real Orin Nano (build + full `cargo test --features onnx,serial,can` pass) |
| permission denied on `/dev/ttyUSB0` | re-login after `usermod -aG dialout`, or check udev rule applied |
| `can0` missing | carrier doesn't expose CAN — use USB-CAN; code path unchanged |
| `cargo build` killed (OOM) | 8 GB RAM: build with `--jobs 2`, or add swap on the SSD |
| ONNX load error | check model input name/shape: `[1, obs_dim]` in, `[1, act_dim]` out (see `training/README.md`) |
