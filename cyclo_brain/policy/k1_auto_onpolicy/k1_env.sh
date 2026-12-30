# Shared Bash environment for the K1 launchers.
app_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
requested_robot_root="${K1_ROBOT_ROOT:-$app_root/../K1_water_RL_handoff}"
if ! robot_root="$(cd -- "$requested_robot_root" 2>/dev/null && pwd)"; then
    printf 'K1 handoff directory missing at %s. Set K1_ROBOT_ROOT to its path.\n' "$requested_robot_root" >&2
    return 1
fi
k1_python="${K1_PYTHON:-$robot_root/../.venv/bin/python}"
if [[ -n "${K1_SITE_PACKAGES:-}" ]]; then
    packages=$K1_SITE_PACKAGES
elif command -v "$k1_python" >/dev/null 2>&1; then
    packages=$("$k1_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
elif [[ -d "$robot_root/environment/site-packages" ]]; then
    k1_python=python3.12
    packages="$robot_root/environment/site-packages"
else
    echo "Run ./setup.sh cuda in the K1 training bundle or set K1_PYTHON." >&2
    return 1
fi
export PYTHONPATH="$app_root:$packages:$robot_root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HX4_TORCH_PATH="$packages"
export O="${K1_AUDIT_ROOT:-$robot_root/artifacts/audit}"
export PANEL=half_angle HX4_STATION_VERSION=station_v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export K1_GUIDE_PROFILE=paired_triple K1_THREE_CONTACT=fixture-v1
export LD_LIBRARY_PATH="$robot_root/environment/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export K1_AUTO_HOME="$app_root"
cd -- "$robot_root"
