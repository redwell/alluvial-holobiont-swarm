# Formal Verification (TLA+ / TLC2) for Alluvial Holobiont Swarm

This directory contains the formal TLA+ state-machine specification of the AHS core engine (`src/ahs/swarm.py`, `src/ahs/models.py`).

## Files

- `AHS_Core.tla`: Full state-machine model covering `propose_chain` (`read_only` and live, including `ActiveCloneCapInv`-guarded canopy spore germination, senescent/distrusted canopy permeability, and Rule 1b adaptive hop early-stopping modeled via nondeterministic 1-hop vs 2-hop chain length `useSecond \in BOOLEAN`), `settle_feedback` (Peripheral Immune Self-Tolerance `trusted` state, 4-way `ADOPT` / `NEUTRAL` off-niche recoil with Hop-0 anti-hijack guard `~adopt2` / `REVOKE` home-epitope tolerance revocation / `REJECT` unproven-cuckoo & same-niche rival strikes, 3-strike Active T-Cell Apoptosis, non-quarantining Gause competitive niche displacement with dangling-tube purge, plus arbitrary interleaving with metabolism/sleep), mitotic clonal `Speciate` (inheriting `trusted`), bounded Wood-Wide-Web reflux in `StepMetabolism` (clearing `trusted` on sporulation), and `RunSleepReplay`. Note: continuous cosine and vitality thresholds (`_opaque_threshold()`, `canopy_vitality_ratio`, `immune_niche_overlap`, `home_epitope_threshold`, `displacement_threshold`, Rule 1b `hop_stop_*` margins) are abstracted as sound nondeterministic guards (`CanPickHop`, `useSecond`, `neutral1`, `neutral2`, `revoke1`, `revoke2`, `dispSet`) in the discrete TLA+ model, while `QUARANTINE_LIMIT = 2` hard quarantine and 3-strike `ActiveChronicOffenderInv` are modeled exactly.
- `AHS_Core_PreFix.cfg` (`FIX_BUGS = FALSE`): Faithfully reproduces the pre-audit `swarm.py` semantics so TLC2 synthesizes concrete counterexamples (e.g., delayed `SettleFeedback` corrupting `SPORE` purity after interleaved `StepMetabolism`).
- `AHS_Core_Liveness.cfg` (`FIX_BUGS = TRUE`, 3 origins, no symmetry): Exhaustively proves all Safety Invariants, Action Properties, and Temporal Liveness (`LivenessQuarantine`, `LivenessSettlement`) across `A -> B -> C` sleep bypasses, reflux, immune quarantine, and two-phase settlement interleaving.
- `AHS_Core_Speciation.cfg` (`FIX_BUGS = TRUE`, 2 origins × 2 clones, symmetry + view): Exhaustively proves clonal speciation energy conservation (`E_parent' + E_clone' = E_parent`), disjoint tube partitioning, clone cap, and sibling-loop prohibition.
- `AHS_Core_Apoptosis.cfg` (`FIX_BUGS = TRUE`, `AMNESTY_ENABLED = FALSE`, 2 origins × 1 clone, `MAX_ENERGY = 7`, `MAX_REJECTS = 3`, `QUARANTINE_LIMIT = 2`, no symmetry): Non-vacuously proves 3-strike Active T-Cell Apoptosis (`ActiveChronicOffenderInv` when `energy > 2` after 2 rejections), partial and lethal competitive niche displacement (`dispSet`), `SporePurityInv`, `ImmuneQuarantineAction`, and temporal liveness (`LivenessQuarantine`, `LivenessSettlement`).
- `AHS_Core_Amnesty.cfg` (`FIX_BUGS = TRUE`, `AMNESTY_ENABLED = TRUE`, 2 origins × 1 clone, `MAX_ENERGY = 5`, `MAX_REJECTS = 3`, `QUARANTINE_LIMIT = 2`, no symmetry): Exhaustively proves Rule 3c sleep-cycle immune amnesty (`249,421` states, `22,793` distinct, `0` errors) preserves all 7 Safety invariants, `ImmuneQuarantineAction` (quarantined spores never directly re-activate), `AmnestyFloorAction` (decays strictly by at most 1 strike per tick toward probation floor `1`, never `0`, while staying `SPORE`), `EnergyConservationAction`, and `LivenessSettlement`.

## Checked Properties

| Property | Kind | Meaning |
| :--- | :---: | :--- |
| `TypeOK` | Safety | Non-negative energy (`0..MAX_ENERGY`), bounded weights/rejects |
| `SporePurityInv` | Safety | Every `SPORE` has `energy = 0`, `~trusted`, zero outgoing tubes, and zero incoming tubes |
| `NoSelfOrSiblingLoopsInv` | Safety | No self-loops (`u != v`) and no same-origin clone loops (`origin[u] != origin[v]`) |
| `TubeCapacityAndDegreeInv` | Safety | `sum_j D_ij <= MAX_CAP` and `degree(i) <= MAX_DEGREE` |
| `ActiveCloneCapInv` | Safety | Active clones per origin `<= MAX_CLONES` |
| `NoPhantomBypassInv` | Safety | Every bypass counted by `RunSleepReplay` survives post-downscale pruning |
| `ActiveChronicOffenderInv` | Safety | No `ACTIVE` cell persists with `rejects >= MAX_REJECTS` (3-strike active T-cell apoptosis) |
| `ImmuneQuarantineAction` | Action | Spores with `rejects >= QUARANTINE_LIMIT` never re-activate |
| `EnergyConservationAction` | Action | `Speciate` conserves exact energy; `StepMetabolism` never creates net energy |
| `AmnestyFloorAction` | Action | Sleep-cycle immune amnesty decays quarantined spores strictly by `<= 1` strike/tick toward probation floor `1` (never `0`) while staying `SPORE` |
| `LivenessQuarantine` | Liveness | When `AMNESTY_ENABLED = FALSE`, quarantined spores stay dormant forever (`[](quarantined => []SPORE)`) |
| `LivenessSettlement` | Liveness | Under weak fairness, pending traces are eventually settled |

## How to Run TLC2

```bash
cd specs
# 1. Verify Pre-Fix counterexample synthesis (expected: Invariant Safety violated at depth 7)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_PreFix.cfg AHS_Core.tla

# 2. Exhaustive Safety + Action + Liveness check (3 origins, no symmetry)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -metadir /tmp/tlc_liveness -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_Liveness.cfg AHS_Core.tla

# 3. Exhaustive Clonal Speciation + Safety + Action check (2 origins x 2 clones)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -metadir /tmp/tlc_speciation -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_Speciation.cfg AHS_Core.tla

# 4. Non-vacuous 3-Strike Apoptosis + Partial Competitive Displacement + Liveness check (MAX_ENERGY=7, MAX_REJECTS=3, QUARANTINE_LIMIT=2)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -metadir /tmp/tlc_apoptosis -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_Apoptosis.cfg AHS_Core.tla

# 5. Rule 3c Sleep-Cycle Immune Amnesty Safety + AmnestyFloorAction + LivenessSettlement check (AMNESTY_ENABLED=TRUE)
java -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC -workers auto -metadir /tmp/tlc_amnesty -cleanup -deadlock -noGenerateSpecTE -config AHS_Core_Amnesty.cfg AHS_Core.tla
```

Corresponding Python counterexample replay & randomized fuzzing tests live in `tests/test_tla_invariants.py`.
