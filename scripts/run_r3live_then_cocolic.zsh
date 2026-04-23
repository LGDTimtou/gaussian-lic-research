#!/usr/bin/env zsh
set -euo pipefail

# -----------------------------
# Editable settings
# -----------------------------
# Set this to your catkin workspace root (the folder that contains devel/ and src/).
CATKIN_WS="${HOME}/catkin_gaussian_loam"

# Choose setup file flavor: zsh or bash
SETUP_SHELL="zsh"

# Delay to let the first launch initialize before starting cocolic.
STARTUP_DELAY_SEC=6

# Launch commands (edit here if you want different configs).
R3LIVE_CMD='roslaunch gaussian_lic r3live.launch'
COCOLIC_CMD='roslaunch cocolic odometry.launch config_path:=config/ct_odometry_r3live.yaml'

# -----------------------------
# Internal helpers
# -----------------------------
SETUP_FILE="${CATKIN_WS}/devel/setup.${SETUP_SHELL}"
LAUNCH_SHELL="${SETUP_SHELL}"
LOG_DIR="${CATKIN_WS}/logs/gaussian_batch_$(date +%Y%m%d_%H%M%S)"

R3LIVE_PID=""
COCOLIC_PID=""

if [[ ! -d "${CATKIN_WS}" ]]; then
  echo "[ERROR] CATKIN_WS does not exist: ${CATKIN_WS}" >&2
  exit 1
fi

if [[ ! -f "${SETUP_FILE}" ]]; then
  echo "[ERROR] Setup file not found: ${SETUP_FILE}" >&2
  echo "        Set SETUP_SHELL to zsh or bash, and verify your workspace path." >&2
  exit 1
fi

if ! command -v "${LAUNCH_SHELL}" >/dev/null 2>&1; then
  echo "[ERROR] Shell not found: ${LAUNCH_SHELL}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

echo "[INFO] Workspace: ${CATKIN_WS}"
echo "[INFO] Setup file: ${SETUP_FILE}"
echo "[INFO] Logs: ${LOG_DIR}"

cleanup() {
  local exit_code=$?
  echo "[INFO] Cleaning up ROS launch processes..."

  if [[ -n "${COCOLIC_PID}" ]]; then
    kill -TERM -- -"${COCOLIC_PID}" 2>/dev/null || true
  fi

  if [[ -n "${R3LIVE_PID}" ]]; then
    kill -TERM -- -"${R3LIVE_PID}" 2>/dev/null || true
  fi

  wait "${COCOLIC_PID}" 2>/dev/null || true
  wait "${R3LIVE_PID}" 2>/dev/null || true

  echo "[INFO] Cleanup complete."
  exit "${exit_code}"
}

trap cleanup EXIT INT TERM

start_launch() {
  local label="$1"
  local command="$2"
  local logfile="$3"

  # Run each launch in its own process group so we can kill all children reliably.
  setsid "${LAUNCH_SHELL}" -c "cd \"${CATKIN_WS}\" && source \"${SETUP_FILE}\" && exec ${command}" \
    >"${logfile}" 2>&1 &

  local pid=$!
  echo "[INFO] ${label} started (PID=${pid}). Log: ${logfile}" >&2
  echo "${pid}"
}

R3LIVE_PID="$(start_launch "r3live" "${R3LIVE_CMD}" "${LOG_DIR}/r3live.log")"

echo "[INFO] Waiting ${STARTUP_DELAY_SEC}s before starting cocolic..."
sleep "${STARTUP_DELAY_SEC}"

COCOLIC_PID="$(start_launch "cocolic" "${COCOLIC_CMD}" "${LOG_DIR}/cocolic.log")"

echo "[INFO] Waiting for cocolic to finish..."
wait "${COCOLIC_PID}"
echo "[INFO] cocolic finished. r3live will be stopped automatically."
