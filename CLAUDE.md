# illa-control: agent notes

Illia-method(RoboEval CoRL 2026 1위)를 SO-101 수건 반 접기에 이식하는 루트 서브모듈. 허브 규칙은 `../CLAUDE.md`,
구성요소 대응은 `docs/method-mapping.md`, 한계는 `docs/limits.md`, 실행법은 `README.md`.

## 두 개의 venv

- **학습 venv** `.venv` (Python 3.12, JAX 0.12 + CUDA 13, openpi @ c23745b + 패치 2개): 학습·추론·데이터 변환·
  정책 서버. `bash setup.sh`로 만들고 명령은 `.venv/bin/python`으로 (`uv run`은 lock으로 재동기화함).
- **시뮬 venv** `../../in-hand/isaac-newton/.venv` (Newton 1.6.1): 롤아웃 워커(`scripts/run_eval.py`,
  `recovery_collect.py`). **여기엔 절대 아무것도 설치하지 않는다** — `illa_control.sim.*`와 `tuning.py`,
  `towel_score.py`는 numpy+msgpack+websockets+cv2만으로 임포트되게 유지한다. 새 의존성이 필요하면 그 제약 안에서
  해결하고, 안 되면 학습 venv 쪽(서버)으로 논리를 옮긴다.

## 절대 규칙

- `../third_party/`는 **읽기만**: 수정·pip install·패치 적용 금지. openpi가 필요하면 `setup.sh`가 `git archive`로
  복사한 `third_party/openpi`(gitignored)를 쓴다. 레퍼런스 패키지는 `illa_control.refs`(`use_roboeval()`,
  `roboeval_module()`, `load_script()`)로만 임포트한다. 작업 뒤 `git -C ../third_party/RoboEvalSolution status --short`이
  비어 있는지 확인.
- **장기 학습 금지**: 16GB 카드라 학습 스텝은 안 돌아간다(docs/limits.md). 스모크·dry-run까지만.
- 데이터·체크포인트·run 출력(`data/`, `outputs/`, `runs/`, `tmp/`, `.venv`, `.uv-cache`, `third_party/`)은 git에 넣지 않는다.
- 백그라운드 서버(정책 서버 등)는 **호출의 파이프에서 완전히 분리**해 띄운다:
  `nohup setsid <cmd> > <log> 2>&1 < /dev/null &`. `( <cmd> & )`는 세션의 stdout을 붙잡는다. 종료는 `pgrep -f`로
  실제 pid를 찾아 kill (`setsid`는 pid가 하나 밀린다).
- GPU를 쓰기 전 `nvidia-smi`로 다른 프로세스 확인.

## 설정·데이터 계약

- 정책 설정은 `illa_control.configs.get_config("pi05_towel")` 하나. 모델은 레퍼런스 `PiModifiedConfig`의 기본값
  (= `pi05_roboeval` 레시피)를 수건 차원으로 `dataclasses.replace`. 머리 폭(태스크 8행·단계 5·togo 11)은 레퍼런스
  그대로 — 바꾸려면 `roboeval_solution`의 모듈 상수까지 묶이므로 의도적으로 건드리지 않았다.
- **액션 = 절대 관절 타깃 12D** (델타 변환 없음). 데이터의 왼쪽 wrist roll이 타깃을 따라가지 못해(편차 중앙값
  0.45 rad) 델타가 무의미하기 때문.
- store 포맷은 레퍼런스 `roboeval_solution.data.store`(rbe_store_v1). 에피소드 메타에 `family="FoldTowel"`,
  `variation`(수건 자세 시나리오), `source`(`demo`/`rollout`/`scripted`/`recovery`), 롤아웃엔 `stage_count`,
  `budget_steps`, `recording_ok`, `t0`이 있어야 레퍼런스 코드가 읽는다.
- 롤아웃 기록 배열(`m_run`, `ev_acc`, `stage_flags`, `rb_counts`, `pred_*`)은 RoboEval 배치를 그대로 따르고,
  `towel_score.step_increments`의 합이 에피소드 메트릭과 일치해야 한다(reconcile).
- success = 데이터셋의 성공 규칙 **+ 양쪽 그리퍼 열림**. 접는 도중 쥔 채로는 성공이 아니다.

## 검증용 명령

```bash
bash setup.sh                                                  # 멱등 + 환경 스모크
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/smoke_inference.py     # π0.5 base → GPU 추론 (~70초, RAM 23GB)
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/train_bc.py --dry-run  # 데이터 경로 전 과정
.venv/bin/python scripts/rl_pipeline.py --config configs/rl_pipeline_towel.yaml --dry-run
# 시뮬 통합(스텁 서버): serve_policy.py --stub replay 를 분리 실행 후
#   <시뮬 venv> scripts/run_eval.py --server ws://127.0.0.1:8791 --out runs/smoke/x --episodes 1 --scenario jitter_small --seed-start 0 --record --client '{"replan": 8, "keep": 0}'
```

정책 서버와 Newton 워커는 통신 프로토콜(`illa_control/sim/protocol.py`)으로만 만난다: 워커는 상태·영상·
inpaint 앵커·추론 설정을 보내고, 표현 변환은 전부 서버가 한다.

## 알려진 갭 (docs/limits.md)

학습·학습된 정책 롤아웃 미실행, `tests/` 비어 있음(검증은 파이프라인 실행으로), 리커버리 retry/track 미구현,
충돌 메트릭(scc/ecc) 항상 0, 카메라 크롭 없음, 파이프라인 YAML은 시작값.
