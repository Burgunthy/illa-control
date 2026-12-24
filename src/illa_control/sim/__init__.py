"""The simulator side: Newton rollouts, metrics, recovery and the wire protocol to the policy server.

Everything under `illa_control.sim` runs in the Newton simulator venv (in-hand): numpy, msgpack, websockets, cv2 only.
"""
