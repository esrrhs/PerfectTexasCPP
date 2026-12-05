# stn2 — legacy pretrained checkpoint

Weights of the final deployed agent from the pre-R70 line, committed directly to the
repository (same `checkpoints/` layout as the sibling projects). Saved 2026-11-03 in
LibTorch `torch::save` format.

## Files

| File | SHA-256 |
|---|---|
| `actor0.pt` | `d70db8c95de9e8494a61a813decb6984049dac4c627bb46ba2abfce292895bbd` |
| `actor1.pt` | `9b84f1a6067ea955f1de194ead23cfbaed3328380242a5c13b2de23ea44ed928` |
| `actor_opt.pt` | `559b5f6ef2fbe72cd60be6aa70deb10a02fc01018e6b078989465377c842496b` |
| `critic0.pt` | `afbddf6b22618ddb93bfd02fb40a6ebfd0d4efaa8a646bcae2c69e88c64e324a` |
| `critic1.pt` | `9d51dc868a4f24f34a1d279665d65bac9952f266bb189adeb0fe358c5509bcd6` |
| `critic_opt.pt` | `acd27ab35e78af87a9601bce9f2be0203c8311a903544dc31f5959d8ddf30c38` |

## Legacy CLI invocation (pre-R70 source tree)

```bash
./perfecttexas slumbot --resume checkpoints/stn2 --temp 0.5 \
    --preflop-fold-vs-3bet-pct 0.70 \
    --river-bluff-pct 0.50 \
    --river-bluff-max-ratio 0
```

## Compatibility warning

This is the **old LSTM architecture** with all auxiliary heads
(`aux1/aux2/aux_act*/opp1/opp2/opp_act*/rng_act*`) and the **old action space**.
It has **no `meta.txt`**, and its tensor shapes do not match the current R70 9-slot
`--ah-net` (paper-strict) network — 8,602,098 actor params vs roughly 0.61M here.

The current binary **will refuse** to load this directory:

```
checkActionSpaceMeta() -> "检查点没有动作空间版本标记 —— 动作空间不兼容"
```

Do **not** create a fake `meta.txt` with `action_space=9` to force loading: the
tensor shapes still will not match. To run these weights, check out the corresponding
pre-R70 revision of the source tree. This directory is a historical / reproducibility
asset only, not an input for the current training or evaluation binary.
