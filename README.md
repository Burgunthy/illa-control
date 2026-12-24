# illa-control

**Illia-method 이식** — [RoboEvalSolution](https://github.com/IliaLarchenko/RoboEvalSolution)
(RoboEval CoRL 2026 1위: π0.5 + off-policy RL + online inference tuning + 실패-분기 리커버리 데이터)와
[lehome_solution](https://github.com/IliaLarchenko/lehome_solution)의 학습 루프를
우리 SO-101 양팔 수건 반 접기 태스크에 그대로 접목한다.

- **데이터**: `../antigravity-robotics/data/fold_towel_scripted_v1/` (LeRobot v3, 100에피, 12D + 3카메라)
- **시뮬(평가·롤아웃)**: `../antigravity-robotics/` Newton 양팔 수건 반접기 (in-hand venv)
- **백본**: openpi π0.5 — `../third_party/{RoboEvalSolution,lehome_solution}` 참조 (수정 금지, import/subclass만)
- 허브 `Burgunthy/robot-gymnasium`의 루트 서브모듈 (folder-rules 준수)

## 상태
초기 스캐폴드 — 세팅 진행 중 (2026-12-24).
