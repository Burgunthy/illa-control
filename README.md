# illa-control

**Illia-method 이식** — [RoboEvalSolution](https://github.com/IliaLarchenko/RoboEvalSolution) (RoboEval CoRL 2026
1위: π0.5 + off-policy RL on the exact challenge score + online inference tuning + failure-branch recovery data)을
SO-101 양팔 수건 반 접기에 그대로 접목한다. SO-101 / LeRobot 관례는 [lehome_solution](https://github.com/IliaLarchenko/lehome_solution)을 따른다.
구성요소별 대응표는 [`docs/method-mapping.md`](docs/method-mapping.md).

- **데이터**: `../antigravity-robotics/data/fold_towel_scripted_v1` (LeRobot v3, 100에피, 12D state/action, 3카메라 480×640)
- **시뮬**: `../antigravity-robotics/gen_towel_dataset.py` (Newton 양팔 수건 반접기, in-hand venv로 구동)
- **레퍼런스**: `../third_party/{RoboEvalSolution,lehome_solution}` — import / subclass만, 수정 금지
- **상태 (2026-12-25)**: 세팅·추론·롤아웃 파이프라인 + **LoRA weight-update 스텝까지 로컬 검증 완료** (16GB 카드:
  피크 11.8 GB, 7.0 s/step). full fine-tuning과 "VLM LoRA + expert full FT"는 16GB에 안 들어감 — [`docs/limits.md`](docs/limits.md).
  실제 학습 런(수천 스텝)은 아직 없음.

## 구조

```text
illa-control/
├── setup.sh                      # openpi export(+패치) → uv sync → 환경 스모크 (third_party는 읽기만)
├── pyproject.toml, uv.lock       # RoboEvalSolution 스택 그대로 (공유 274패키지 버전 동일), Python 3.12
├── configs/
│   └── rl_pipeline_towel.yaml    # RL 루프 설정 (모든 키 = scripts/rl_pipeline.py 플래그)
├── src/illa_control/
│   ├── refs.py                   # 레퍼런스 접근 (sys.path·스크립트 로드; pip install 안 함)
│   ├── configs/pi05_towel.py     # 정책/학습 설정: RoboEval `pi05_roboeval`를 수건 차원으로 재매개변수화
│   ├── policies/towel_policy.py  # lehome_policy 패턴의 입출력 변환 + PiModified 정책 서브클래스 + 가중치 로더
│   ├── data/                     # LeRobot 리더 → rbe store 변환 → TowelDataset(RoboEvalDataset)
│   ├── towel_score.py            # 수건 점수 → 보상·value 타깃·baseline·GAE (score_reward의 수건판)
│   ├── tuning.py                 # 추론 파라미터 공간 18개 + Thompson sampling (ParamSearch 재사용)
│   ├── serving.py                # 정책 서버 (요청→응답, 후보 랭킹, 스텁)
│   ├── training/lora_train.py     # 16GB LoRA 학습 스텝 (openpi LoRA + optax.MultiSteps, 어댑터 병합 export)
│   ├── sim/                      # 시뮬 venv 쪽: 프로토콜·메트릭(단계/slip)·env·롤아웃 워커·리커버리
│   └── rl/                       # advantage 재계산, 파이프라인 오케스트레이터
├── scripts/
│   ├── fetch_pi05_base.py        # π0.5 base 가중치 (공개 GCS, 12.4 GB)
│   ├── convert_dataset.py        # LeRobot → towel store (+ 읽기 역검증)
│   ├── prepare_assets.py         # 정규화 통계·상관 Cholesky·FAST 토크나이저·점수 기준값
│   ├── train_bc.py               # 학습 진입 (레퍼런스 trainer 호출; --dry-run은 모델 제외 전 과정)
│   ├── serve_policy.py           # 정책 서버 (--base / --checkpoint-dir / --stub)
│   ├── run_eval.py               # Newton 롤아웃: 평가·수집·스크립트 라운드·리커버리 (시뮬 venv)
│   ├── recovery_collect.py       # 실패 에피소드 분기 리커버리 (시뮬 venv)
│   ├── compute_advantages.py     # 롤아웃 풀 advantage 재계산
│   ├── rl_pipeline.py            # BC 웜업 → collect → recover → scripted → advantages → train
│   ├── smoke_inference.py        # π0.5 base → 수건 모델 → GPU 추론 스모크
│   ├── train_lora_smoke.py       # N스텝 LoRA 학습 스모크 (GPU 학습 → CPU 병합 export, 두 프로세스)
│   └── check_policy_server.py    # 떠 있는 정책 서버에 데이터셋 프레임 질의
├── tests/
│   └── test_lora_train.py        # LoRA 스텝의 toy 검증 (누적=전체 배치, 병합식, trainable 필터)
└── docs/                         # method-mapping.md, limits.md
```

## 환경 세팅

```bash
git clone --recurse-submodules https://github.com/IliaLarchenko/RoboEvalSolution.git ../third_party/RoboEvalSolution
git clone --recurse-submodules https://github.com/IliaLarchenko/lehome_solution.git ../third_party/lehome_solution
bash setup.sh                                   # .venv (Python 3.12, JAX 0.12 + CUDA 13, openpi @ c23745b + 패치 2개)
.venv/bin/python scripts/fetch_pi05_base.py     # 공개 GCS 버킷의 π0.5 base (HF 사본들은 이 계정에 404)
```

CUDA 13 플러그인이라 드라이버 ≥ 580이 필요하고, 그 미만은 `bash setup.sh --cuda12`. 이후 명령은 `.venv/bin/python`로
(`uv run`은 lock으로 재동기화함). `../third_party/`는 절대 수정하지 않는다: openpi는 `git archive`로 읽어와
`third_party/openpi`(gitignored)에 복사한 뒤 레퍼런스 패치를 적용하고, 레퍼런스 패키지는 `src/`을 sys.path에 올려 import한다.

## 실행 순서

```bash
# 1. 데이터 → store, 2. 에셋 (학습 venv)
.venv/bin/python scripts/convert_dataset.py          # data/stores/demos (100에피, 2.5 GB) + 읽기 역검증
.venv/bin/python scripts/prepare_assets.py           # outputs/assets/pi05_towel/towel/{norm_stats.json, fast_tokenizer/, reference.json}

# 3. 모델 경로 스모크 (GPU 6.3 GB)
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/smoke_inference.py

# 4. 학습 준비 확인 / 학습 (학습은 80GB급 GPU에서, docs/limits.md)
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/train_bc.py --dry-run

# 5. 롤아웃: 정책 서버(학습 venv) + Newton 워커(시뮬 venv). 서버는 호출의 파이프에서 완전히 분리해 띄운다.
XLA_PYTHON_CLIENT_PREALLOCATE=false nohup .venv/bin/python scripts/serve_policy.py --checkpoint-dir <export> --port 8765 \
    > runs/serve.log 2>&1 < /dev/null &
PYGLET_HEADLESS=1 /media/jth/p31/projects/in-hand/isaac-newton/.venv/bin/python scripts/run_eval.py \
    --server ws://localhost:8765 --out runs/eval_x --episodes 10 --scenario all
PYGLET_HEADLESS=1 <시뮬 venv python> scripts/run_eval.py --server none --out runs/scripted_x --scripted --episodes 5

# 6. RL 루프 (계획 확인 후 실행)
.venv/bin/python scripts/train_bc.py --dry-run 2>/dev/null; .venv/bin/python scripts/rl_pipeline.py --config configs/rl_pipeline_towel.yaml --dry-run

# 7. LoRA 학습 스모크 — 16GB에 들어감 (피크 11.8 GB, 7.0 s/step). 학습(GPU) → export(CPU) 두 프로세스.
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/train_lora_smoke.py --steps 20
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py --checkpoint-dir runs/lora_smoke/<run>/export_merged --port 8765
.venv/bin/python -m pytest -q tests            # LoRA 스텝 단위 테스트 (CPU)
```

통합 테스트(모델 없이 시뮬 쪽 전 구간): `serve_policy.py --stub replay`가 demo 0번 에피소드의 관절 타깃을 재생하고,
`run_eval.py --episodes 1 --scenario jitter_small --seed-start 0 --record`가 그대로 접는다.

## 검증 결과 (2026-12-24~25, jth-PC RTX 4060 Ti 16 GB)

| 항목 | 결과 |
| --- | --- |
| 환경 | `setup.sh` 멱등(재실행 시 "already exported/applied") + 스모크 "environment OK"; JAX 0.12.0.1 `cuda:0`, torch 2.14.1+cu130 |
| Lock | 레퍼런스 `uv.lock`와 공유 274패키지 버전 차이 0 |
| LeRobot 리더 | 0.7.1산 v3.0 데이터셋을 lerobot 0.6.1로 읽음; 무작위 12프레임에서 lerobot 디코더와 state·action·3영상 일치 |
| 변환 | 100에피 / 21,300프레임 / 5 store / 2.5 GB / 94.5초; 읽기 역검증 통과 |
| 에셋 | 21,300 청크에서 통계·360×360 Cholesky; FAST 토큰 평균 34.6 / p99 65 / 최대 80 |
| 학습 배치 | 레퍼런스 데이터로더로 첫 배치 0.28초 (actions [B,30,12], 관측 필드 26개) |
| **π0.5 추론** | 2,847,626,685 파라미터 bf16 5.70 GB on GPU, **VRAM 6.3 GB**, 로드 42초, 첫 호출 8.8초, 웜 0.26초; 인페인팅·요청별 설정·best-of-4(Q헤드 랭킹) 동작 |
| **롤아웃 통합** | Newton + 스텁 재생: success @130스텝(4.3초), 5단계 순차 도달, tp 1.0, fold_ratio 0.43, 재생 오차 0.0, store 전 배열 기록 |
| 스크립트 라운드 | 시나리오별 2에피: 성공 5 / skipped 3 / 에러 0 → 점수 기준값 실측 |
| advantage | 실제 기록 store에서 증분의 합 = 13개 메트릭 정확 일치; advantage·togo_td 기록 |
| 리커버리 | 5분기 0에러: drop·peak·back2s 성공 저장(3), perturb·reverse는 budget 실패로 미저장 |
| **LoRA 학습 스텝** | VLM+Expert LoRA + 신규 모듈 trainable 70.66M, micro-batch 2×8: 피크 **11.78 GB** (JAX in-use 9.27 GB), **7.0 s/step**, 20스텝 유한, 세 그룹 모두 grad non-zero |
| LoRA 체크포인트 | 저장 13초 → CPU 병합 export 48초 → 기존 `serve_policy.py`로 로드·추론 OK (액션 [30,12] 유한) |

**안 된 것**: 실제 학습 런, 학습된 정책의 롤아웃, 실제 롤아웃 위의 advantage·튜닝, LoRA용 LR 결정,
full fine-tuning과 "VLM LoRA + expert full FT"(16GB 불가), retry/track 리커버리, 충돌 메트릭 — [`docs/limits.md`](docs/limits.md).
