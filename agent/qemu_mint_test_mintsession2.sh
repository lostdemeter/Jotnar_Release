#!/usr/bin/env bash
# Fresh Linux Mint 22.3 install test on mintsession2 (offline CPU bundle).
#
#   ~/qemu_mint_test.sh prepare   # QEMU, ISO, 64G disk, 10G bundle image
#   ~/qemu_mint_test.sh install   # boot the Mint ISO (VNC)
#   ~/qemu_mint_test.sh boot      # boot the installed disk (VNC)
#   ~/qemu_mint_test.sh clean     # remove the VM images (not the ISO)
#
# From your workstation:
#   ssh -L 5901:localhost:5901 mintsession2
#   vncviewer localhost:5901
#
# The VM has no network. The CPU bundle is on a second virtio disk
# (/dev/vdb). After Mint is installed:
#   sudo mkdir -p /mnt/bundle
#   sudo mount /dev/vdb /mnt/bundle
#   cd /mnt/bundle && ./install.sh
set -euo pipefail

WORK=${QEMU_WORK:-$HOME/qemu-mint}
MINT_VERSION=${MINT_VERSION:-22.3}
ISO_NAME="linuxmint-${MINT_VERSION}-cinnamon-64bit.iso"
ISO_URL="https://mirrors.edge.kernel.org/linuxmint/stable/${MINT_VERSION}/${ISO_NAME}"
BUNDLE_TAR=${BUNDLE_TAR:-$HOME/jotnar-agent-v0.11.0-linux-x86_64-cpu.tar.zst}
BUNDLE_STAGE="$WORK/bundle-stage"
DISK="$WORK/mint-${MINT_VERSION}.img"
BUNDLE_IMG="$WORK/bundle.img"
DISK_SIZE=${DISK_SIZE:-64G}
BUNDLE_IMG_SIZE=${BUNDLE_IMG_SIZE:-10G}

usage() {
  cat <<'EOF'
Modes:
  prepare   install QEMU if needed, fetch the ISO, create the disks
  install   boot the Mint ISO
  boot      boot the installed Mint disk
  clean     remove the VM disk and bundle image (keeps the ISO)

Env:
  BUNDLE_TAR     CPU bundle tar (default ~/jotnar-agent-v0.11.0-linux-x86_64-cpu.tar.zst)
  QEMU_WORK      work dir (default ~/qemu-mint)
  MINT_VERSION   default 22.3
  DISK_SIZE      default 64G
EOF
}

need_sudo() {
  if sudo -n true 2>/dev/null; then
    sudo -n "$@"
  else
    echo "sudo needs a password. Run: sudo $*" >&2
    exit 2
  fi
}

ensure_qemu() {
  if ! command -v qemu-system-x86_64 >/dev/null 2>&1; then
    echo "== installing qemu-system-x86 =="
    need_sudo apt-get update
    need_sudo apt-get install -y qemu-system-x86
  fi
}

ensure_zstd() {
  if ! command -v zstd >/dev/null 2>&1; then
    echo "== installing zstd =="
    need_sudo apt-get install -y zstd
  fi
}

prepare() {
  mkdir -p "$WORK"
  ensure_qemu
  ensure_zstd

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

  if [ ! -f "$BUNDLE_STAGE/install.sh" ]; then
    [ -f "$BUNDLE_TAR" ] || {
      echo "CPU bundle tar not found: $BUNDLE_TAR" >&2
      echo "Copy jotnar-agent-v0.11.0-linux-x86_64-cpu.tar.zst to $HOME" >&2
      exit 2
    }
    echo "== extracting CPU bundle =="
    rm -rf "$BUNDLE_STAGE"
    mkdir -p "$BUNDLE_STAGE"
    tar --zstd -xf "$BUNDLE_TAR" -C "$BUNDLE_STAGE" --strip-components=1
  fi

  if [ ! -f "$BUNDLE_IMG" ]; then
    echo "== creating bundle ext4 image ($BUNDLE_IMG_SIZE) =="
    truncate -s "$BUNDLE_IMG_SIZE" "$BUNDLE_IMG"
    mke2fs -q -t ext4 -F -d "$BUNDLE_STAGE" "$BUNDLE_IMG"
    rm -rf "$BUNDLE_STAGE"
  fi

  echo "bundle image: $BUNDLE_IMG"
  echo
  echo "From your workstation: ssh -L 5901:localhost:5901 $(hostname)"
  echo "Then: vncviewer localhost:5901"
  echo "Next: $0 install"
}

common() {
  ensure_qemu
  [ -f "$DISK" ] || { echo "missing $DISK; run prepare" >&2; exit 2; }
  [ -f "$BUNDLE_IMG" ] || { echo "missing $BUNDLE_IMG; run prepare" >&2; exit 2; }
  echo "VNC: localhost:5901 (tunnel: ssh -L 5901:localhost:5901 $(hostname))"
  echo "Guest bundle disk: /dev/vdb"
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

clean() {
  rm -f "$DISK" "$BUNDLE_IMG"
  rm -rf "$BUNDLE_STAGE"
  echo "removed $DISK, $BUNDLE_IMG, $BUNDLE_STAGE (ISO kept)"
}

case "${1:-}" in
  prepare) prepare ;;
  install) install ;;
  boot) boot ;;
  clean) clean ;;
  -h|--help|help|"") usage ;;
  *) echo "unknown mode: $1" >&2; usage; exit 2 ;;
esac
