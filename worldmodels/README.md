# 비디오·월드 모델

Wan 계열 모델로 텍스트→영상 생성, 실시간 월드 탐험, 게임 렌더링을 실행합니다.

## 모델과 데모

| 모델 | 로컬 실행 | 프로젝트 | 웹 데모 |
|---|---|---|---|
| FastFrames-S (1.3B) | [텍스트 → 영상](#fastframes-s) | [프로젝트 페이지](https://apple-aiml-research.github.io/ml-fastframes/) | [Hugging Face](https://huggingface.co/spaces/linoyts/fastframes-s-live) |
| FastFrames-L (14B) | [텍스트 → 영상](#fastframes-l) | [프로젝트 페이지](https://apple-aiml-research.github.io/ml-fastframes/) | [Hugging Face](https://huggingface.co/spaces/linoyts/fastframes-l-live) |
| FastFrames-LingBot (1.3B) | [실시간 월드 탐험 · 카메라 경로 영상](#fastframes-lingbot) | [프로젝트 페이지](https://technology.robbyant.com/lingbot-world-v2) · [데모](https://apple-aiml-research.github.io/ml-fastframes/#interactive-demo) | [Reactor](https://www.reactor.inc/models/lingbot-world-2) |
| EdenLive (5B) | [샘플 영상 · 실시간 게임](#edenlive-5b) | [프로젝트 페이지](https://vast-eden.ai/?p=edenlive) · [데모](https://www.youtube.com/watch?v=NbWLqOfP3XI) | [Cryo Crossing · Reactor](https://www.reactor.inc/models/eden-live) |
| Matrix-Game 4.0 (5B) | [실시간 레이싱](#matrix-game-40-city-racing) | [프로젝트 페이지](https://matrix-game-v4-0.github.io/page/) | [City Racing · Reactor](https://www.reactor.inc/matrix-game-4/play?world=racing) · [게임 선택](https://www.reactor.inc/matrix-game-4) |

## 실행 환경

| 항목 | 버전 |
|---|---|
| GPU | [NVIDIA B200](https://developer.nvidia.com/cuda-gpus) 1장 |
| GPU architecture | Blackwell · `sm_100` · compute capability 10.0 |
| NVIDIA 드라이버 | 590.48.01 |
| 플랫폼 | Linux x86-64 |
| Python | 3.12.3 |

| PyTorch | CUDA |
|---|---|
| `2.9.1` | 12.8 |
| `2.12.0` | 13.2 |
| `2.13.0` | 13.0 |
| `2.15.0` | 13.4 |

FastFrames와 EdenLive는 CUDA 12.8, 13.0, 13.2에서 Python 3.10.22를 사용합니다.

[B200 데모 벤치마크](doc/b200-benchmark.md)

## 공통 준비

저장소 루트에서 submodule을 초기화합니다.

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init -- worldmodels/src
```

`git`, `uv`, `ffmpeg`를 준비한 뒤 저장소 루트에서 아래 명령을 실행합니다.

```bash
cd worldmodels
wm_root="$PWD"
ff_env="$wm_root/.venvs/fastframes"
eden_env="$wm_root/.venvs/edenlive"
matrix_env="$wm_root/.venvs/matrix-game"

install_runtime() {
  local project="$1"
  local option="${2:-torch2.15.0_cuda13.4}"
  local profile

  case "$option" in
    torch2.9.1_cuda12.8) profile=cu128 ;;
    torch2.12.0_cuda13.2) profile=cu132 ;;
    torch2.13.0_cuda13.0) profile=cu130 ;;
    torch2.15.0_cuda13.4) profile=cu134 ;;
    *) printf '지원하지 않는 설치 옵션입니다. %s\n' "$option" >&2; return 2 ;;
  esac

  local env_dir="$wm_root/.venvs/$project"
  local deps="$wm_root/requirements/$project.txt"
  local python_version="3.12.3"
  local pins="$wm_root/requirements/$profile.txt"

  if [ "$profile" != cu134 ]; then
    env_dir="$env_dir-$profile"
    case "$project" in
      fastframes)
        python_version="3.10.22"
        deps="$wm_root/requirements/fastframes-py310.txt"
        ;;
      edenlive)
        python_version="3.10.22"
        deps="$wm_root/src/edenlive/realtime/requirements.txt"
        ;;
      matrix-game)
        deps="$wm_root/requirements/matrix-game-base.txt"
        ;;
    esac
  fi

  test -f "$pins" && test -f "$deps" || return 2
  if [ ! -x "$env_dir/bin/python" ]; then
    uv venv --python "$python_version" "$env_dir" || return
  fi
  uv pip install --python "$env_dir/bin/python" \
    --index-url "https://download.pytorch.org/whl/$profile" \
    -r "$pins" &&
  uv pip install --python "$env_dir/bin/python" \
    -c "$pins" -r "$deps" || return

  case "$project" in
    fastframes) ff_env="$env_dir" ;;
    edenlive) eden_env="$env_dir" ;;
    matrix-game) matrix_env="$env_dir" ;;
  esac
}
```

모델의 설치 섹션에서 사용할 PyTorch와 CUDA 조합의 명령 한 줄을 실행합니다. 설치와 실행은 같은 셸에서 진행합니다. 새 셸에서는 해당 환경 변수를 `.venvs/<프로젝트>-cuXYZ` 경로로 지정합니다. 예를 들어 CUDA 12.8의 접미사는 `cu128`입니다. 기본 환경인 PyTorch 2.15.0과 CUDA 13.4는 `.venvs/<프로젝트>`를 사용합니다.

## FastFrames-S

### 설치

```bash
# PyTorch 2.9.1 / CUDA 12.8
install_runtime fastframes torch2.9.1_cuda12.8

# PyTorch 2.12.0 / CUDA 13.2
install_runtime fastframes torch2.12.0_cuda13.2

# PyTorch 2.13.0 / CUDA 13.0
install_runtime fastframes torch2.13.0_cuda13.0

# PyTorch 2.15.0 / CUDA 13.4
install_runtime fastframes torch2.15.0_cuda13.4
```

FastFrames-S 체크포인트와 Causal Forcing++ 가중치, Wan 공용 파일을 받습니다.

```bash
(
  cd "$wm_root/src/fastframes"
  "$ff_env/bin/hf" download apple/FastFrames-S \
    --include 'fastframes-s/*' --local-dir "$wm_root/models/fastframes"
  "$ff_env/bin/hf" download zhuhz22/Causal-Forcing \
    causal-forcing++/framewise-2step.pt --local-dir "$wm_root/models/fastframes"
  "$ff_env/bin/hf" download Wan-AI/Wan2.1-T2V-1.3B \
    --exclude 'diffusion_pytorch_model*' --local-dir "$wm_root/models/fastframes/Wan2.1-T2V-1.3B"
)
```

### 실행

텍스트 프롬프트로 영상을 생성합니다. 출력은 `outputs/fastframes-s.mp4`입니다.

```bash
(
  cd "$wm_root/src/fastframes"
  PYTHONPATH="$PWD" "$ff_env/bin/python" scripts/generate.py \
    --model ff-s --checkpoint-dir "$wm_root/models/fastframes" \
    --prompt "A small dog in a yellow raincoat walking on a cobblestone street at dusk" \
    --seed 0 --output "$wm_root/outputs/fastframes-s.mp4"
)
```

## FastFrames-L

### 설치

```bash
# PyTorch 2.9.1 / CUDA 12.8
install_runtime fastframes torch2.9.1_cuda12.8

# PyTorch 2.12.0 / CUDA 13.2
install_runtime fastframes torch2.12.0_cuda13.2

# PyTorch 2.13.0 / CUDA 13.0
install_runtime fastframes torch2.13.0_cuda13.0

# PyTorch 2.15.0 / CUDA 13.4
install_runtime fastframes torch2.15.0_cuda13.4
```

FastFrames-L 체크포인트와 Wan 14B의 공용 파일을 받습니다.

```bash
(
  cd "$wm_root/src/fastframes"
  "$ff_env/bin/hf" download apple/FastFrames-L \
    --include 'fastframes-l/*' --local-dir "$wm_root/models/fastframes"
  "$ff_env/bin/hf" download Wan-AI/Wan2.1-T2V-14B \
    --exclude 'diffusion_pytorch_model*' --local-dir "$wm_root/models/fastframes/Wan2.1-T2V-14B"
)
```

### 실행

텍스트 프롬프트로 영상을 생성합니다. 출력은 `outputs/fastframes-l.mp4`입니다. [FastFrames 추론 문서](https://github.com/apple-aiml-research/ml-fastframes/blob/main/docs/inference.md)

```bash
(
  cd "$wm_root/src/fastframes"
  PYTHONPATH="$PWD" "$ff_env/bin/python" scripts/generate.py \
    --model ff-l --checkpoint-dir "$wm_root/models/fastframes" \
    --prompt "A small dog in a yellow raincoat walking on a cobblestone street at dusk" \
    --seed 0 --output "$wm_root/outputs/fastframes-l.mp4"
)
```

## FastFrames-LingBot

LingBot-World v2 1.3B의 DiT에 LingBot 전용 FastFrames KV refiner와 pixel decoder를 붙여 카메라 입력에 따라 장면을 생성합니다.

### 설치

```bash
# PyTorch 2.9.1 / CUDA 12.8
install_runtime fastframes torch2.9.1_cuda12.8

# PyTorch 2.12.0 / CUDA 13.2
install_runtime fastframes torch2.12.0_cuda13.2

# PyTorch 2.13.0 / CUDA 13.0
install_runtime fastframes torch2.13.0_cuda13.0

# PyTorch 2.15.0 / CUDA 13.4
install_runtime fastframes torch2.15.0_cuda13.4
```

체크포인트를 받습니다. 14B 저장소에서는 1.3B 데모가 공유하는 T5, 토크나이저, VAE를 받습니다.

```bash
(
  cd "$wm_root/src/fastframes"
  "$ff_env/bin/hf" download apple/FastFrames-S \
    --include 'lingbot-1.3b/*' --local-dir "$wm_root/models/fastframes"
  "$ff_env/bin/hf" download robbyant/lingbot-world-v2-1.3b-causal-fast \
    --local-dir "$wm_root/models/fastframes/lingbot-world-v2-1.3b-causal-fast/transformers"
  "$ff_env/bin/hf" download robbyant/lingbot-world-v2-14b-causal-fast \
    --include 'models_t5_umt5-xxl-enc-bf16.pth' --include 'Wan2.1_VAE.pth' \
    --include 'google/umt5-xxl/*' --local-dir "$wm_root/models/fastframes/lingbot-world-v2-14b-causal-fast"
)
```

### 실행

#### 실시간 월드 탐험

데모 서버를 시작한 뒤 `http://localhost:8000`을 엽니다. 예제를 선택하거나 이미지와 프롬프트를 입력한 후 **Start world**를 누릅니다. WASD로 이동하고 좌우 화살표로 시점을 돌립니다. 원격 GPU 서버에서 실행한다면 데모 문서의 SSH 포트 포워딩 절차를 따르세요. [LingBot 로컬 데모 문서](https://github.com/apple-aiml-research/ml-fastframes/blob/main/docs/lingbot.md#interactive-demo-13b)

```bash
(
  cd "$wm_root/src/fastframes"
  LINGBOT_WORLD_ROOT="$wm_root/src/lingbot-world-v2" \
    PYTHONPATH="$PWD" "$ff_env/bin/python" apps/lingbot/demo.py --gpus 1 \
    --checkpoint-dir "$wm_root/models/fastframes"
)
```

#### 카메라 경로를 따라 영상 생성

예제 카메라 경로를 따라 `outputs/lingbot-camera-path.mp4`를 생성합니다.

```bash
(
  cd "$wm_root/src/fastframes"
  lingbot_root="$wm_root/src/lingbot-world-v2"
  LINGBOT_WORLD_ROOT="$lingbot_root" \
    PYTHONPATH="$PWD" "$ff_env/bin/python" apps/lingbot/generate.py --model lingbot-1.3b \
    --checkpoint-dir "$wm_root/models/fastframes" \
    --example "$lingbot_root/examples/00" --frames 29 \
    --output "$wm_root/outputs/lingbot-camera-path.mp4"
)
```

## EdenLive 5B

### 설치

```bash
# PyTorch 2.9.1 / CUDA 12.8
install_runtime edenlive torch2.9.1_cuda12.8

# PyTorch 2.12.0 / CUDA 13.2
install_runtime edenlive torch2.12.0_cuda13.2

# PyTorch 2.13.0 / CUDA 13.0
install_runtime edenlive torch2.13.0_cuda13.0

# PyTorch 2.15.0 / CUDA 13.4
install_runtime edenlive torch2.15.0_cuda13.4
```

Node.js와 GPU 드라이버에 맞는 NVIDIA EGL 라이브러리가 필요합니다. 브라우저 의존성을 설치합니다. [EdenLive 설치 문서](https://github.com/VAST-AI-Research/EdenLive#installation)

```bash
(
  cd "$wm_root/src/edenlive/realtime"
  uv pip install --python "$eden_env/bin/python" --no-deps \
    -e ./flashdreams -e ./apps/cam2v -e ./integrations_v2/eden
  "$eden_env/bin/python" -m playwright install chromium
  npm install --prefix games
  cudart="$(find "$eden_env" -name libcudart.so.13 -print -quit)"
  test -n "$cudart" && ln -sfn "$cudart" "$eden_env/lib/libcudart.so"
)
```

Git LFS로 샘플 영상을 준비하고 5B few-step 체크포인트를 받습니다.

```bash
git -C "$wm_root/src/edenlive" lfs pull --include='examples/samples/**'
uvx --from huggingface-hub hf download VAST-AI/EdenLive \
  --include 'dit-5b/*' --include 'vae-5b/*' --include 'decoder-5b/*' \
  --include 'scheduler-5b/*' --include 'umt5/*' --include 'vision-encoder/*' \
  --local-dir "$wm_root/models/edenlive"
```

### 실행

#### 녹화된 샘플 렌더링

공식 설치 문서의 오프라인 영상 입출력 패키지를 추가한 뒤 샘플을 렌더링합니다. 출력은 `outputs/edenlive/`입니다. [오프라인 설치 문서](https://github.com/VAST-AI-Research/EdenLive#installation)

```bash
(
  cd "$wm_root/src/edenlive"
  "$eden_env/bin/python" -m edenlive.scripts.infer --config edenlive/configs/wan22_5b_720p_few_step.yaml \
    "model.pretrained_dir=$wm_root/models/edenlive" \
    "inference.output_dir=$wm_root/outputs/edenlive"
)
```

#### 실시간 Ember Den 플레이

EdenLive 서버를 시작합니다. 원격 접속의 TURN 설정은 공식 문서를 따르세요. [EdenLive 실시간 실행 문서](https://github.com/VAST-AI-Research/EdenLive/tree/main/realtime)

```bash
(
  cd "$wm_root/src/edenlive/realtime"
  export EDEN_MODEL_ROOT="$wm_root/models/edenlive"
  export LD_LIBRARY_PATH="$eden_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  CUDA_VISIBLE_DEVICES=0 "$eden_env/bin/python" -m torch.distributed.run \
    --standalone --nproc_per_node=1 run.py game2v-eden-world-v2-5b-taehv \
    --mode webrtc --host 127.0.0.1 --port 8089 -- \
    --no-ui --no-compile --wait-for-start --total-blocks 10000 --game ember-den
)
```

브라우저에서 `http://localhost:8089`를 열고 **Ember Den → Stream play**를 선택합니다. 서버는 Ctrl+C로 종료합니다.

## Matrix-Game 4.0 City Racing

### 설치

```bash
# PyTorch 2.9.1 / CUDA 12.8
install_runtime matrix-game torch2.9.1_cuda12.8

# PyTorch 2.12.0 / CUDA 13.2
install_runtime matrix-game torch2.12.0_cuda13.2

# PyTorch 2.13.0 / CUDA 13.0
install_runtime matrix-game torch2.13.0_cuda13.0

# PyTorch 2.15.0 / CUDA 13.4
install_runtime matrix-game torch2.15.0_cuda13.4
```

공식 문서의 네이티브 게임과 GStreamer 의존성을 설치합니다. NVIDIA EGL 라이브러리와 MediaMTX도 준비합니다. [네이티브 설치 문서](https://github.com/SkyworkAI/Matrix-Game/blob/main/Matrix-Game-4/docs/installation.md) · [MediaMTX 1.21.4](https://github.com/bluenviron/mediamtx/releases/tag/v1.21.4)

```bash
uv pip install --python "$matrix_env/bin/python" --no-deps \
  -e "$wm_root/src/matrix-game/Matrix-Game-4"
```

레이싱 모델과 게임 리소스를 받습니다.

```bash
(
  cd "$wm_root/src/matrix-game/Matrix-Game-4"
  for bundle in game-assets models; do
    "$matrix_env/bin/matrix-game" download --manifest "releases/$bundle.json" \
      --repo-id Skywork/Matrix-Game-4.0 --repo-type model \
      --revision 2c53100457da7abcf0e966f75637c644d3423a63 \
      --scene racing --resources "$wm_root/models/matrix-game-4"
    "$matrix_env/bin/matrix-game" verify --manifest "releases/$bundle.json" \
      --scene racing --resources "$wm_root/models/matrix-game-4"
  done
)
```

레이싱 게임을 빌드합니다.

```bash
(
  cd "$wm_root/src/matrix-game/Matrix-Game-4"
  bash scripts/build_racing.sh -DRACING_ASSET_ROOT="$wm_root/models/matrix-game-4/racing"
)
```

### 실행

별도 터미널의 `src/matrix-game/Matrix-Game-4/`에서 `mediamtx configs/mediamtx.yml`로 미디어 서버를 시작합니다. 모델 서버를 시작합니다. GStreamer는 GI와 NumPy가 설치된 시스템 Python을 사용합니다. [City Racing 실행 문서](https://github.com/SkyworkAI/Matrix-Game/blob/main/Matrix-Game-4/docs/racing.md)

```bash
(
  cd "$wm_root/src/matrix-game/Matrix-Game-4"
  export STUDIO_WEBRTC_PYTHON=/usr/bin/python3
  CUDA_VISIBLE_DEVICES=0 "$matrix_env/bin/matrix-game" serve --scene racing \
    --resources "$wm_root/models/matrix-game-4" --preset realtime \
    --prompt-mode dynamic --prompt-interval-chunks 1 --fps 24
)
```

브라우저에서 `http://localhost:8025/`를 열고 **Play**를 누릅니다. 원격 서버에서 실행할 때는 공식 문서의 포트 포워딩 설정을 사용하세요. [Matrix-Game 브라우저 접속 문서](https://github.com/SkyworkAI/Matrix-Game/blob/main/Matrix-Game-4/docs/online.md#remote-browser-over-ssh)

## PTX 9.4 JIT 오류

PTX 9.4를 로드할 때 `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222)이 나오면 NVIDIA Forward Compatibility 패키지를 사용합니다. NVIDIA CUDA APT 저장소가 등록된 Ubuntu 24.04 x86-64에서 아래 명령을 실행합니다. [NVIDIA Forward Compatibility 문서](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)

```bash
compat_root="$wm_root/.venvs/cuda-compat"
mkdir -p "$compat_root"
(
  cd "$compat_root" &&
    apt-get download 'cuda-compat-13-4=615.71.10-1ubuntu1' &&
    dpkg-deb -x cuda-compat-13-4_615.71.10-1ubuntu1_amd64.deb .
)
```

실행할 명령 앞에 `LD_LIBRARY_PATH`를 지정합니다. 아래 예제의 `kernel.py`는 실행할 스크립트 경로입니다. EdenLive와 Matrix-Game에서는 해당 가상환경의 Python을 사용합니다.

```bash
compat_lib="$compat_root/usr/local/cuda-13.4/compat"
LD_LIBRARY_PATH="$compat_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$ff_env/bin/python" kernel.py
```

## Acknowledgments

코드와 모델을 공개한 아래 프로젝트의 기여자들에게 감사드립니다.

- [Wan](https://github.com/Wan-Video)
- [FastFrames](https://github.com/apple-aiml-research/ml-fastframes)
- [LingBot-World v2](https://github.com/robbyant/lingbot-world-v2)
- [EdenLive](https://github.com/VAST-AI-Research/EdenLive)
- [Matrix-Game](https://github.com/SkyworkAI/Matrix-Game)
