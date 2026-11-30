"""PartyMimic V2.4 motion post-processing (OFF by default; opt-in `./pm postprocess <dance|npz>`, `--postprocess [profile]` on ./pm run / ./partymimic.sh).

A thin orchestration layer over the existing, already-tested code: refprep (ankle soft limit, velocity limit, ground calibration, root-fix, final lift) and contact_refine
(contact identification incl. ballistic flight validation, planted-foot solver = foot-slip optimisation).  The only new algorithm is the local `smooth` step.
Never overwrites the source npz; 50 Hz / frame count / root orientation / contact timing are asserted unchanged; a before/after report (JSON + Markdown + PNG, optional mp4) is mandatory.
Layers: config (steps / profiles / validation registry) -> steps (pure data path) -> contact (phases, protected airborne windows) -> compare (before/after table + invariants)
-> figure / video -> api (write files, orchestration, CLI glue) -> runhook (binding a postprocessed motion to a training run).
"""
