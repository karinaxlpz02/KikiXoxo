#!/bin/zsh
set -euo pipefail

cd "$(dirname "$0")"

ENV_FILE="$PWD/../../.env"
if [[ -f "$ENV_FILE" ]]; then
  set -a
  source "$ENV_FILE"
  set +a
fi

if [[ -f "$PWD/assets/user-supplied/mp4.mp4" ]]; then
  export MUSETALK_VIDEO="$PWD/assets/user-supplied/mp4.mp4"
else
  export MUSETALK_VIDEO="$PWD/assets/sample_avatar.mp4"
fi
export ARTIST_PROJECT_ROOT="$(cd ../.. && pwd)"
export MUSETALK_MODEL_DIR="$PWD/models/MuseTalk-1.5-q4"
export MUSETALK_LANDMARKER="$PWD/models/face_landmarker.task"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"

UV="$PWD/.tools/bin/uv"
FFMPEG_PATH="$("$PWD/.venv/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
export FFMPEG_BINARY="$FFMPEG_PATH"
export PATH="$(dirname "$FFMPEG_PATH"):$PWD/.tools/bin:$PATH"

echo "Starting KikiXoxo. Text uses the OpenAI API when configured; the generated ElevenLabs voice needs ELEVENLABS_API_KEY. Lip-sync runs locally."
PORT=7860
while "$PWD/.venv/bin/python" -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT)) == 0 else 1)"; do
  (( PORT += 1 ))
done
export GRADIO_SERVER_PORT="$PORT"
echo "Opening the page at http://127.0.0.1:$PORT"
"$UV" run --no-sync musetalk-avatar &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT INT TERM

for _ in {1..90}; do
  if curl -fsS "http://127.0.0.1:$PORT" >/dev/null 2>&1; then
    open "http://127.0.0.1:$PORT"
    wait "$server_pid"
    exit $?
  fi
  sleep 1
done

echo "The demo did not start. Review the setup output above."
wait "$server_pid"
