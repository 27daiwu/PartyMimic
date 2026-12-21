# shellcheck shell=bash
# Source this file before starting Python on WSL2 (NVIDIA GPU paravirtualisation).
#
# Warp 1.16 can report "CUDA error 100: no CUDA-capable device is detected" when the WSL2
# libcuda is not found before other CUDA libraries. The Windows NVIDIA driver exposes it at
# /usr/lib/wsl/lib/libcuda.so.1. Only on WSL2, and only when that file exists, prepend the
# directory to LD_LIBRARY_PATH. Native Linux is untouched; CUDA_VISIBLE_DEVICES is not set here.
#
# PM_WSL_CUDA_LIB_DIR exists for tests/unusual mounts; the default is the standard WSL2 path.
if [ -n "${WSL_DISTRO_NAME:-}" ] || grep -qi microsoft /proc/version 2>/dev/null; then
  _pm_wsl_cuda_lib_dir="${PM_WSL_CUDA_LIB_DIR:-/usr/lib/wsl/lib}"
  if [ -f "${_pm_wsl_cuda_lib_dir}/libcuda.so.1" ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":${_pm_wsl_cuda_lib_dir}:"*) ;;
      *)
        if [ -n "${LD_LIBRARY_PATH:-}" ]; then
          LD_LIBRARY_PATH="${_pm_wsl_cuda_lib_dir}:${LD_LIBRARY_PATH}"
        else
          LD_LIBRARY_PATH="${_pm_wsl_cuda_lib_dir}"
        fi
        export LD_LIBRARY_PATH
        ;;
    esac
  fi
  unset _pm_wsl_cuda_lib_dir
fi
