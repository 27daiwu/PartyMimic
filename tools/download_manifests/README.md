# Download checksum manifests

These files are consumed by `tools/download_data.sh`. Each line is `sha256  repo-relative-path`, so a complete
checkout can also be verified directly with `sha256sum -c tools/download_manifests/<name>.sha256`.

| Manifest | Pinned source |
|---|---|
| `g1_description.sha256` | `lvhaidong/LAFAN1_Retargeting_Dataset` @ `ce1572906efe6157840e8474d5a0d7aa87481e74` (URDF + 38 meshes) |
| `lafan1_g1.sha256` | same dataset/revision (40 G1-retargeted clips) |
| `rp1_28dof_meshes.sha256` | `Roboparty/rp1_description` @ `19081d6f9fd5b613a304a7749f5886b30eb7a022` (31 meshes) |
| `unitree_mujoco_g1.sha256` | `unitreerobotics/unitree_mujoco` @ `1a37b051a10be723405b7ed6dc839361af036d88` (`g1_29dof.xml` + 36 meshes it references) |

The RP1 + DH116S manifest lives with its downstream files at `assets/rp1_dh116s/SHA256SUMS`; its source pin is
`Roboparty/PartyMimic` @ `b8836053acb2f096477b896dd5231e498f073aa9`. Pretrained checkpoint hashes are in
`tools/download_data.sh` (`g1_mlp.pt` / `rp1_mlp.pt`).
