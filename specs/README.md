# Formal Verification (TLA+ / TLC2) for Alluvial Holobiont Swarm

This directory contains the formal TLA+ state-machine specification of the AHS core engine (`src/ahs/swarm.py`, `src/ahs/models.py`).

## Files

- `AHS_Core.tla`: Full state-machine model covering `propose_chain` (`read_only` and live, including `ActiveCloneCapInv`-guarded canopy spore germination), `settle_feedback` (3-way `ADOPT` / `NEUTRAL` passive-bystander LTD sparing / `REJECT` false-claimant immune attribution, plus arbitrary interleaving with metabolism/sleep), mitotic clonal `Speciate`, bounded Wood-Wide-Web reflux in `StepMetabolism`, and `RunSleepReplay`. Note: continuous cosine thresholds (`_opaque_threshold()`, 1-strike immune margin) are abstracted as nondeterministic guards (`CanPickHop`, `neutral2`) in the discrete TLA+ model, while `QUARANTINE_LIMIT = 2` hard quarantine is modeled exactly.
- `AHS_Core_PreFix.cfg` (`FIX_BUGS = FALSE`): Faithfully reproduces the pre-audit `swarm.py` semantics so TLC2 synthesizes concrete counterexamples (e.g., delayed `SettleFeedback` corrupting `SPORE` purity after interleaved `StepMetabolism`).
- `AHS_Core_Liveness.cfg` (`FIX_BUGS = TRUE`, 3 origins, no symmetry): Exhaustively proves all Safety Invariants, Action Properties, and Temporal Liveness (`LivenessQuarantine`, `LivenessSettlement`) across `A -> B -> C` sleep bypasses, reflux, immune quarantine, and two-phase settlement interleaving.
- `AHS_Core_Speciation.cfg` (`FIX_BUGS = TRUE`, 2 origins × 2 clones, symmetry + view): Exhaustively proves clonal speciation energy conservation (`E_parent' + E_clone' = E_parent`), disjoint tube partitioning, clone cap, and sibling-loop prohibition.

## Checked Properties

| Property | Kind | Meaning |
| :--- | :---: | :--- |
| `TypeOK` | Safety | Non-negative energy (`0..MAX_ENERGY`), bounded weights/rejects |
| `SporePurityInv` | Safety | Every `SPORE` has `energy = 0`, zero outgoing tubes, and zero incoming tubes |
| `NoSelfOrSiblingLoopsInv` | Safety | No self-loops (`u != v`) and no same-origin clone loops (`origin[u] != origin[v]`) |
| `TubeCapacityAndDegreeInv` | Safety | `sum_j D_ij <= MAX_CAP` and `degree(i) <= MAX_DEGREE` |
| `ActiveCloneCapInv` | Safety | Active clones per origin `<= MAX_CLONES` |
| `NoPhantomBypassInv` | Safety | Every bypass counted by `RunSleepReplay` survives post-downscale pruning |
| `ImmuneQuarantineAction` | Action | Spores with `rejects >= QUARANTINE_LIMIT` never re-activate |
| `EnergyConservationAction` | Action | `Speciate` conserves exact energy; `StepMetabolism` never creates net energy |
| `LivenessQuarantine` | Liveness | Quarantined spores stay dormant forever (`[](quarantined => []SPORE)`) |
| `LivenessSettlement` | Liveness | Under weak fairness, pending traces are eventually settled |

## How to Run TLC2

```bash
cd specs
# 1. Verify Pre-Fix counterexample synthesis (expected: Invariant Safety violated at depth 6)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_PreFix.cfg AHS_Core.tla

# 2. Exhaustive Safety + Action + Liveness check (3 origins, no symmetry)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -metadir /tmp/tlc_liveness -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_Liveness.cfg AHS_Core.tla

# 3. Exhaustive Clonal Speciation + Safety + Action check (2 origins x 2 clones)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -metadir /tmp/tlc_speciation -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_Speciation.cfg AHS_Core.tla
```

Corresponding Python counterexample replay & randomized fuzzing tests live in `tests/test_tla_invariants.py`.
