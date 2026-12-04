#!/usr/bin/env bash
# Fresh Linux Mint install test for the offline CPU bundle.
#
#   ./qemu_mint_test.sh prepare   # ISO, 64G raw disk, bundle ext4 image
#   ./qemu_mint_test.sh install   # boot the Mint ISO over VNC
#   ./qemu_mint_test.sh boot      # boot the installed disk over VNC
#
# Why CPU: a QEMU guest on this host has no GPU passthrough. The CPU bundle
# exercises the installer, model, tools, Jotnar runner, audio assets, and
# parity without CUDA/ROCm.
#
# The bundle is exposed as a second raw ext4 disk. It is mounted inside the
# guest and installed with no network and no extra tooling.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
WORK=${QEMU_WORK:-$HOME/qemu-mint}
MINT_VERSION=${MINT_VERSION:-22.3}
ISO_NAME="linuxmint-${MINT_VERSION}-cinnamon-64bit.iso"
ISO_URL="https://mirrors.edge.kernel.org/linuxmint/stable/${MINT_VERSION}/${ISO_NAME}"
BUNDLE_DIR=${BUNDLE_DIR:-$ROOT/dist/jotnar-agent-v0.11.0-linux-x86_64-cpu}
DISK="$WORK/mint-${MINT_VERSION}.img"
BUNDLE_IMG="$WORK/bundle.img"
DISK_SIZE=${DISK_SIZE:-64G}
BUNDLE_IMG_SIZE=${BUNDLE_IMG_SIZE:-10G}

usage() {
  cat <<'EOF'
Modes:
  prepare   download/verify the ISO, create the disk and bundle image
  install   boot the ISO (install Mint over VNC)
  boot      boot the installed Mint disk
Env:
  QEMU_WORK      work dir (default ~/qemu-mint)
  MINT_VERSION   default 22.3
  BUNDLE_DIR     unpacked CPU bundle dir
  DISK_SIZE      default 64G
EOF
}

require_qemu() {
  command -v qemu-system-x86_64 >/dev/null 2>&1 || {
    echo "qemu-system-x86_64 not found. Install it first:" >&2
    echo "  sudo apt-get install -y qemu-system-x86" >&2
    exit 2
  }
}

require_bundle() {
  [ -f "$BUNDLE_DIR/install.sh" ] || [ -f "$BUNDLE_DIR/bin/jotnar-agent-rs" ] || {
    echo "CPU bundle not found: $BUNDLE_DIR" >&2
    echo "Build it with: agent/make_bundle.sh --backend cpu ..." >&2
    exit 2
  }
}

prepare() {
  mkdir -p "$WORK"
  if [ ! -f "$WORK/$ISO_NAME" ]; then
    echo "== downloading $ISO_NAME =="
    curl -L --fail --show-error -o "$WORK/$ISO_NAME.part" "$ISO_URL"
    mv "$WORK/$ISO_NAME.part" "$WORK/$ISO_NAME"
  fi
  echo "ISO: $WORK/$ISO_NAME"

  [ -f "$DISK" ] || {
    echo "== creating $DISK_SIZE raw disk =="
    truncate -s "$DISK_SIZE" "$DISK"
  }

  require_bundle
  if [ ! -f "$BUNDLE_IMG" ]; then
    echo "== creating bundle ext4 image ($BUNDLE_IMG_SIZE) =="
    truncate -s "$BUNDLE_IMG_SIZE" "$BUNDLE_IMG"
    mke2fs -q -t ext4 -F -d "$BUNDLE_DIR" "$BUNDLE_IMG"
  fi
  echo "bundle image: $BUNDLE_IMG"
  echo
  echo "Next: $0 install"
}

common() {
  require_qemu
  [ -f "$DISK" ] || { echo "missing $DISK; run prepare" >&2; exit 2; }
  [ -f "$BUNDLE_IMG" ] || { echo "missing $BUNDLE_IMG; run prepare" >&2; exit 2; }
  echo "VNC: 127.0.0.1:5901  (vncviewer 127.0.0.1:5901)"
  echo "Guest bundle disk: /dev/vdb (mount it after Mint is installed)"
  exec qemu-system-x86_64 \
    -enable-kvm -cpu host -smp 8 -m 8192 \
    -drive file="$DISK",format=raw,if=virtio \
    -drive file="$BUNDLE_IMG",format=raw,if=virtio \
    -device virtio-vga -device usb-tablet \
    -display none -vnc 127.0.0.1:1 \
    -nic none "$@"
}

install() {
  [ -f "$WORK/$ISO_NAME" ] || { echo "missing ISO; run prepare" >&2; exit 2; }
  common -cdrom "$WORK/$ISO_NAME" -boot d
}

boot() {
  common -boot c
}

case "${1:-}" in
  prepare) prepare ;;
  install) install ;;
  boot) boot ;;
  -h|--help|help|"") usage ;;
  *) echo "unknown mode: $1" >&2; usage; exit 2 ;;
esac
