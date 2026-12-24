"""Illia-method adaptation: off-policy RL + online inference tuning on pi0.5 for the SO-101 towel half-fold.

Method and code layout follow RoboEvalSolution (CoRL 2026 RoboEval challenge, 1st place), with the SO-101 policy
/ LeRobot data conventions of lehome_solution. Both live under `../third_party` and are only imported / subclassed
(`illa_control.refs`); nothing there is edited or pip-installed.

Importing this package stays cheap: the Newton rollout workers import `illa_control.sim.*` from the simulator venv
(numpy + msgpack + websockets only). Everything that needs JAX / openpi sits behind `illa_control.refs`.
"""

__version__ = "0.1.0"
