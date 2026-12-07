"""V2.13 B-line variant: g1mj_ythn + the deployment guard SLEW/TORQUE stages in the training loop.

Identical to `g1mj_ythn` except `deploy_slew`, which turns on the full POS -> SLEW -> TORQUE -> POS2 chain
(src/partymimic/deploy_guard.py) with the shipped `target_speed_frac` = 0.80 and `torque_cmd_frac` = 1.00,
so the policy is trained against the command it will actually be sent. Everything else — randomization,
delay, effort/mass scale, target clip — is unchanged, so an A/B against `g1mj_ythn` isolates this one term.
"""
from dataclasses import replace

from partymimic.g1mj_ythn.g1mj_ythn_constants import SPEC as BASE

_dr = replace(BASE.dr, deploy_slew=(0.80, 1.00))
SPEC = replace(BASE, name="g1mj_ythn_slew", dr=_dr)
