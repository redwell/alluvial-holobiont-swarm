------------------------------ MODULE AHS_Core ------------------------------
(*
 * Formal TLA+ Specification of Alluvial Holobiont Swarm (AHS) Core Engine
 * Maps directly to:
 *   - src/ahs/models.py  (KnowledgeCell, QueryTrace, CellState)
 *   - src/ahs/swarm.py   (propose_chain, settle_feedback, _maybe_speciate,
 *                         step_metabolism, run_sleep_replay)
 *
 * Integer-scaled fixed-point model so TLC2 exhaustively checks all reachable
 * states for Safety Invariants, Action Properties, and Temporal Liveness.
 *
 * Setting FIX_BUGS = FALSE faithfully models the pre-audit swarm.py semantics
 * and allows TLC2 to automatically synthesize concrete counterexamples for:
 *   1. Stale/interleaved trace settlement corrupting SPORE purity
 *   2. Phantom bypass creation & pruning inside a single run_sleep_replay call
 *   3. Reflux energy overshoot violating energy non-creation in step_metabolism
 *   4. Dangling incoming tubes to SPORE cells after settle_feedback eviction
 *
 * Setting FIX_BUGS = TRUE models the hardened state machine and verifies that
 * every safety, action, and liveness property holds across the entire state space.
 *)

EXTENDS Integers, FiniteSets, Sequences, TLC

CONSTANTS
    ORIGINS,            \* Set of base document origin IDs, e.g., {"o1", "o2", "o3"}
    MAX_CLONES,         \* Max active sibling cells per origin (e.g., 2)
    MAX_ENERGY,         \* Scaled integer energy cap (e.g., 6)
    MAX_REJECTS,        \* Cap on tracked rejection_count (e.g., 3)
    QUARANTINE_LIMIT,   \* Adaptive immune quarantine threshold (2)
    MAX_CAP,            \* Scaled tube capacity sum_j D_ij <= MAX_CAP (e.g., 4)
    MAX_DEGREE,         \* Max outgoing tubes per cell (e.g., 2)
    PRUNE_THRESH,       \* Sleep prune threshold (e.g., 2)
    BYPASS_MIN_EDGE,    \* Min parent edge weight to synthesize bypass (e.g., 3)
    REFLUX_NUM,         \* Numerator of reflux rate * dt (e.g., 1)
    REFLUX_DEN,         \* Denominator of reflux rate * dt (e.g., 1; big dt tests overshoot!)
    FIX_BUGS,           \* BOOLEAN: FALSE reproduces pre-fix swarm.py bugs; TRUE verifies fixes
    AMNESTY_ENABLED     \* BOOLEAN: TRUE models Rule 3c sleep-cycle immune amnesty (floor = 1 probation)

ASSUME MAX_CLONES >= 1
ASSUME MAX_ENERGY >= 2
ASSUME QUARANTINE_LIMIT >= 1 /\ QUARANTINE_LIMIT <= MAX_REJECTS
ASSUME MAX_CAP >= PRUNE_THRESH /\ PRUNE_THRESH >= 1
ASSUME AMNESTY_ENABLED \in BOOLEAN

\* Static pool of cell slots: slot (o, k) represents origin o, clone index k \in 1..MAX_CLONES
CELLS == ORIGINS \X (1..MAX_CLONES)

OriginOf(c) == c[1]
IsBaseCell(c) == c[2] = 1

VARIABLES
    exists,             \* [CELLS -> BOOLEAN]: whether cell slot has been instantiated
    state,              \* [CELLS -> {"ACTIVE", "SPORE"}]
    energy,             \* [CELLS -> Int] (allow Int so pre-fix overshoot is detectable!)
    rejects,            \* [CELLS -> 0..MAX_REJECTS]
    trusted,            \* [CELLS -> BOOLEAN]: peripheral immune self-tolerance (adoption_count >= 1)
    tubes,              \* [CELLS -> [CELLS -> 0..MAX_CAP]]
    pending,            \* Sequence of at most 1 pending QueryTrace:
                        \*   record [cells |-> Seq(CELLS), germ |-> SUBSET CELLS, readOnly |-> BOOLEAN]
    lastBypasses,       \* Set of <<a, c>> bypass pairs counted as created in last RunSleepReplay
    lastMetab           \* BOOLEAN: TRUE iff last transition was StepMetabolism (for EnergyConservationAction)

vars == <<exists, state, energy, rejects, trusted, tubes, pending, lastBypasses, lastMetab>>

-----------------------------------------------------------------------------
(* Helper operators *)

RECURSIVE SumSet(_, _)
SumSet(f, S) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN f[x] + SumSet(f, S \ {x})

ExistingCells == {c \in CELLS : exists[c]}
ActiveCells   == {c \in CELLS : exists[c] /\ state[c] = "ACTIVE"}
SporeCells    == {c \in CELLS : exists[c] /\ state[c] = "SPORE"}

TotalEnergy == SumSet(energy, ExistingCells)

OutTubes(c) == {t \in CELLS : tubes[c][t] > 0}
OutWeight(c) == SumSet(tubes[c], CELLS)

ActiveSiblings(o) == {c \in ActiveCells : OriginOf(c) = o}

ZeroTubeMap == [t \in CELLS |-> 0]

Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b
Clamp(v, lo, hi) == IF v < lo THEN lo ELSE IF v > hi THEN hi ELSE v

\* Downscale integer approximation of floor(w * 3 / 4) for sleep homeostasis
Downscale(w) == (w * 3) \div 4

\* Enforce outgoing degree <= MAX_DEGREE and sum <= MAX_CAP by keeping strongest edges and clamping
\* (Exact discrete analog of _enforce_tube_capacity)
EnforceCap(tmap, c) ==
    LET nonzero == {t \in CELLS : tmap[t] > 0}
        kept ==
            IF Cardinality(nonzero) <= MAX_DEGREE THEN nonzero
            ELSE \* deterministically keep MAX_DEGREE heaviest edges
                CHOOSE S \in SUBSET nonzero :
                    /\ Cardinality(S) = MAX_DEGREE
                    /\ \A x \in S, y \in (nonzero \ S) : tmap[x] >= tmap[y]
        trimmed == [t \in CELLS |-> IF t \in kept THEN tmap[t] ELSE 0]
        total == SumSet(trimmed, CELLS)
    IN IF total <= MAX_CAP THEN trimmed
       ELSE [t \in CELLS |-> (trimmed[t] * MAX_CAP) \div total]

\* Remove all incoming tubes pointing into deadSet across all cells
PurgeIncoming(tMat, deadSet) ==
    [u \in CELLS |-> [v \in CELLS |-> IF v \in deadSet THEN 0 ELSE tMat[u][v]]]

-----------------------------------------------------------------------------
(* Initial State: one base ACTIVE cell per origin, zero tubes, no pending trace *)

Init ==
    /\ exists = [c \in CELLS |-> IsBaseCell(c)]
    /\ state  = [c \in CELLS |-> "ACTIVE"]
    /\ energy = [c \in CELLS |-> IF IsBaseCell(c) THEN Min(3, MAX_ENERGY) ELSE 0]
    /\ rejects = [c \in CELLS |-> 0]
    /\ trusted = [c \in CELLS |-> FALSE]
    /\ tubes  = [c \in CELLS |-> ZeroTubeMap]
    /\ pending = <<>>
    /\ lastBypasses = {}
    /\ lastMetab = FALSE

-----------------------------------------------------------------------------
(* Action 1: ProposeChainReadOnly (frozen evaluation)
 * Must NEVER mutate exists, state, energy, rejects, or tubes!
 *)

ProposeChainReadOnly ==
    /\ Len(pending) = 0
    /\ \E c1 \in ExistingCells :
        \* Either active cell or unquarantined dormant spore
        /\ (state[c1] = "ACTIVE" \/ (state[c1] = "SPORE" /\ rejects[c1] < QUARANTINE_LIMIT))
        /\ UNCHANGED <<exists, state, energy, rejects, trusted, tubes>>
        /\ lastBypasses' = {}
        /\ lastMetab' = FALSE
        /\ pending' = IF FIX_BUGS
                      THEN <<>>   \* read_only traces are never enqueued for mutation (or rejected at settle)
                      ELSE <<[cells |-> <<c1>>, germ |-> {}, readOnly |-> TRUE]>>

-----------------------------------------------------------------------------
(* Action 2: ProposeChainLive (Phase 1 of two-phase credit assignment)
 * Picks a 1-hop or 2-hop chain of distinct-origin cells.
 * May germinate a dormant spore ONLY if rejects[c] < QUARANTINE_LIMIT.
 *)

CanPickHop(c) ==
    exists[c] /\ (
        state[c] = "ACTIVE"
        \/ (
            state[c] = "SPORE"
            /\ rejects[c] < QUARANTINE_LIMIT
            /\ ((~FIX_BUGS) \/ Cardinality(ActiveSiblings(OriginOf(c))) < MAX_CLONES)
        )
    )

ProposeChainLive ==
    /\ Len(pending) = 0
    /\ \E c1 \in CELLS :
        /\ CanPickHop(c1)
        /\ \E useSecond \in BOOLEAN, c2 \in CELLS :
            /\ (~useSecond => c2 = c1)
            /\ (useSecond => CanPickHop(c2) /\ OriginOf(c2) # OriginOf(c1))
            /\ LET chosen == IF useSecond THEN <<c1, c2>> ELSE <<c1>>
                   chosenSet == IF useSecond THEN {c1, c2} ELSE {c1}
                   germSet == {c \in chosenSet : state[c] = "SPORE"}
               IN
               /\ state' = [c \in CELLS |-> IF c \in germSet THEN "ACTIVE" ELSE state[c]]
               /\ energy' = [c \in CELLS |-> IF c \in germSet THEN 2 ELSE energy[c]]
               /\ pending' = <<[cells |-> chosen, germ |-> germSet, readOnly |-> FALSE]>>
               /\ UNCHANGED <<exists, rejects, trusted, tubes>>
               /\ lastBypasses' = {}
               /\ lastMetab' = FALSE

-----------------------------------------------------------------------------
(* Action 3: SettleFeedback (Phase 2 of two-phase credit assignment)
 * Settles the pending trace with arbitrary LLM adoption decisions (adopted vs rejected per hop).
 * Crucially, TLC also explores interleavings where StepMetabolism or RunSleepReplay ran
 * between ProposeChainLive and SettleFeedback!
 *)

SettleFeedback ==
    /\ Len(pending) = 1
    /\ LET tr == Head(pending)
           chain == tr.cells
           n == Len(chain)
           c1 == chain[1]
           c2 == IF n = 2 THEN chain[2] ELSE c1
       IN
       IF FIX_BUGS /\ tr.readOnly THEN
           \* Hardened guard: reject settling read-only traces without mutating state
           /\ pending' = <<>>
           /\ UNCHANGED <<exists, state, energy, rejects, trusted, tubes>>
           /\ lastBypasses' = {}
           /\ lastMetab' = FALSE
       ELSE
           \E adopt1 \in BOOLEAN, adopt2 \in BOOLEAN, neutral1 \in BOOLEAN, neutral2 \in BOOLEAN,
              revoke1 \in BOOLEAN, revoke2 \in BOOLEAN :
               /\ (n = 1 => (adopt2 = FALSE /\ neutral2 = FALSE /\ revoke2 = FALSE))
               /\ (neutral1 => (FIX_BUGS /\ ~adopt1 /\ ~adopt2 /\ ~revoke1 /\ c1 \notin tr.germ /\ trusted[c1]))
               /\ (neutral2 => (FIX_BUGS /\ n = 2 /\ ~adopt2 /\ ~revoke2 /\ c2 \notin tr.germ))
               /\ (revoke1 => (FIX_BUGS /\ ~adopt1 /\ trusted[c1]))
               /\ (revoke2 => (FIX_BUGS /\ n = 2 /\ ~adopt2 /\ trusted[c2]))
               /\ LET
                    \* Under FIX_BUGS, skip cells that already sporulated during an interleaved step
                    eff1 == (~FIX_BUGS) \/ (state[c1] = "ACTIVE")
                    eff2 == (n = 2) /\ ((~FIX_BUGS) \/ (state[c2] = "ACTIVE"))

                    adoptedOrigins ==
                        (IF eff1 /\ adopt1 THEN {OriginOf(c1)} ELSE {})
                        \cup (IF eff2 /\ adopt2 THEN {OriginOf(c2)} ELSE {})

                    \* Active rivals eligible for Gause niche competitive displacement
                    dispCandidates ==
                        IF FIX_BUGS /\ adoptedOrigins # {}
                        THEN {u \in ActiveCells : OriginOf(u) \notin adoptedOrigins}
                        ELSE {}
                  IN
                  \E dispSet \in SUBSET dispCandidates :
                  LET
                    \* Compute post-settlement energy, state, rejects, trusted for c1 and c2
                    r1_new ==
                        IF ~eff1 THEN rejects[c1]
                        ELSE IF adopt1 THEN Max(0, rejects[c1] - 1)
                        ELSE IF neutral1 THEN rejects[c1]
                        ELSE Min(MAX_REJECTS, rejects[c1] + 1)

                    e1_new ==
                        IF ~eff1 THEN energy[c1]
                        ELSE IF adopt1 THEN Min(MAX_ENERGY, energy[c1] + 2)
                        ELSE IF neutral1 THEN energy[c1]
                        ELSE IF (c1 \in tr.germ) \/ (FIX_BUGS /\ r1_new >= MAX_REJECTS) THEN 0
                        ELSE Max(0, energy[c1] - 2)

                    s1_new ==
                        IF ~eff1 THEN state[c1]
                        ELSE IF adopt1 \/ neutral1 THEN state[c1]
                        ELSE IF (c1 \in tr.germ) \/ (e1_new = 0) THEN "SPORE"
                        ELSE state[c1]

                    r2_new ==
                        IF ~eff2 THEN rejects[c2]
                        ELSE IF adopt2 THEN Max(0, rejects[c2] - 1)
                        ELSE IF neutral2 THEN rejects[c2]
                        ELSE Min(MAX_REJECTS, rejects[c2] + 1)

                    e2_new ==
                        IF ~eff2 THEN energy[c2]
                        ELSE IF adopt2 THEN Min(MAX_ENERGY, energy[c2] + 2)
                        ELSE IF neutral2 THEN energy[c2]
                        ELSE IF (c2 \in tr.germ) \/ (FIX_BUGS /\ r2_new >= MAX_REJECTS) THEN 0
                        ELSE Max(0, energy[c2] - 2)

                    s2_new ==
                        IF ~eff2 THEN state[c2]
                        ELSE IF adopt2 \/ neutral2 THEN state[c2]
                        ELSE IF (c2 \in tr.germ) \/ (e2_new = 0) THEN "SPORE"
                        ELSE state[c2]

                    \* Post-hop energy/state before competitive displacement
                    ePostHop == [c \in CELLS |->
                        IF c = c1 THEN e1_new
                        ELSE IF n = 2 /\ c = c2 THEN e2_new
                        ELSE energy[c]]

                    sPostHop == [c \in CELLS |->
                        IF c = c1 THEN s1_new
                        ELSE IF n = 2 /\ c = c2 THEN s2_new
                        ELSE state[c]]

                    \* Competitive niche displacement deducts energy from non-adopted active rivals
                    \* WITHOUT incrementing rejects[u] (no false immune quarantine)
                    newEnergy == [c \in CELLS |->
                        IF c \in dispSet /\ sPostHop[c] = "ACTIVE"
                        THEN Max(0, ePostHop[c] - 2)
                        ELSE ePostHop[c]]

                    newState == [c \in CELLS |->
                        IF c \in dispSet /\ sPostHop[c] = "ACTIVE" /\ newEnergy[c] = 0
                        THEN "SPORE"
                        ELSE sPostHop[c]]

                    newRejects == [c \in CELLS |->
                        IF c = c1 THEN r1_new
                        ELSE IF n = 2 /\ c = c2 THEN r2_new
                        ELSE rejects[c]]

                    \* Peripheral self-tolerance state: set TRUE on genuine adoption,
                    \* revoked on home-epitope rejection or any transition to SPORE
                    newTrusted == [c \in CELLS |->
                        IF newState[c] = "SPORE" THEN FALSE
                        ELSE IF c = c1 /\ eff1 THEN
                            IF adopt1 THEN TRUE
                            ELSE IF revoke1 THEN FALSE
                            ELSE trusted[c1]
                        ELSE IF n = 2 /\ c = c2 /\ eff2 THEN
                            IF adopt2 THEN TRUE
                            ELSE IF revoke2 THEN FALSE
                            ELSE trusted[c2]
                        ELSE trusted[c]]

                    newlyDead == {c \in CELLS : state[c] = "ACTIVE" /\ newState[c] = "SPORE"}

                    \* Tube update on c1 -> c2
                    t_c1_updated ==
                        IF n = 2 /\ eff1 /\ eff2 /\ adopt1 /\ adopt2 /\ c1 # c2
                           /\ ((~FIX_BUGS) \/ (OriginOf(c1) # OriginOf(c2) /\ newState[c1] = "ACTIVE" /\ newState[c2] = "ACTIVE"))
                        THEN
                            LET raw == [tubes[c1] EXCEPT ![c2] = Min(MAX_CAP, @ + 2)]
                            IN EnforceCap(raw, c1)
                        ELSE IF n = 2 /\ eff2 /\ ~adopt2 /\ tubes[c1][c2] > 0
                        THEN
                            LET decayed == tubes[c1][c2] \div 2
                            IN [tubes[c1] EXCEPT ![c2] = IF decayed < 1 THEN 0 ELSE decayed]
                        ELSE tubes[c1]

                    \* Pre-fix bug: germinated_from_spore rejection forgot tubes.clear(),
                    \* and eviction left dangling incoming tubes from other cells!
                    t_after_local == [c \in CELLS |->
                        IF c = c1 /\ newState[c1] = "SPORE" /\ (FIX_BUGS \/ ~(c1 \in tr.germ)) THEN ZeroTubeMap
                        ELSE IF n = 2 /\ c = c2 /\ newState[c2] = "SPORE" /\ (FIX_BUGS \/ ~(c2 \in tr.germ)) THEN ZeroTubeMap
                        ELSE IF FIX_BUGS /\ c \in dispSet /\ newState[c] = "SPORE" THEN ZeroTubeMap
                        ELSE IF c = c1 THEN t_c1_updated
                        ELSE tubes[c]]

                    t_final == IF FIX_BUGS THEN PurgeIncoming(t_after_local, newlyDead)
                               ELSE t_after_local
                  IN
                  /\ state' = newState
                  /\ energy' = newEnergy
                  /\ rejects' = newRejects
                  /\ trusted' = newTrusted
                  /\ tubes' = t_final
                  /\ pending' = <<>>
                  /\ UNCHANGED <<exists>>
                  /\ lastBypasses' = {}
                  /\ lastMetab' = FALSE

-----------------------------------------------------------------------------
(* Action 4: Speciate (Rule 2b: Mitotic clonal split of high-energy polysemous cell)
 * Strictly conserves energy: E_parent' + E_clone' = E_parent,
 * respects MAX_CLONES per origin, and cleanly partitions outgoing tubes.
 *)

Speciate ==
    /\ \E p \in ActiveCells :
        /\ energy[p] >= MAX_ENERGY
        /\ Cardinality(ActiveSiblings(OriginOf(p))) < MAX_CLONES
        /\ \E slot \in CELLS :
            /\ OriginOf(slot) = OriginOf(p)
            /\ ~exists[slot]
            /\ LET eClone == energy[p] \div 2
                   eParent == energy[p] - eClone  \* Exact integer conservation!
                   \* Non-deterministically partition outgoing tubes between parent and clone
               IN \E toClone \in SUBSET OutTubes(p) :
                   /\ exists' = [exists EXCEPT ![slot] = TRUE]
                   /\ state'  = [state  EXCEPT ![slot] = "ACTIVE"]
                   /\ energy' = [energy EXCEPT ![p] = eParent, ![slot] = eClone]
                   /\ rejects' = [rejects EXCEPT ![slot] = 0]
                   /\ trusted' = [trusted EXCEPT ![slot] = trusted[p]]
                   /\ tubes' = [tubes EXCEPT
                        ![p]    = [t \in CELLS |-> IF t \in toClone THEN 0 ELSE tubes[p][t]],
                        ![slot] = [t \in CELLS |-> IF t \in toClone THEN tubes[p][t] ELSE 0]]
                   /\ UNCHANGED <<pending>>
                   /\ lastBypasses' = {}
                   /\ lastMetab' = FALSE

-----------------------------------------------------------------------------
(* Action 5: StepMetabolism (Rule 3: Wood-Wide-Web reflux, tube decay, metabolism, sporulation)
 * Models bounded reflux under FIX_BUGS so donor energy NEVER goes negative before clamping.
 *)

StepMetabolism ==
    /\ (ActiveCells # {} \/ (AMNESTY_ENABLED /\ \E c \in SporeCells : rejects[c] >= QUARANTINE_LIMIT))
    /\ LET
         \* Compute pairwise reflux from each active cell u to active partner v with tubes[u][v] > 0
         RawFlux(u, v) ==
             IF u \in ActiveCells /\ v \in ActiveCells /\ tubes[u][v] > 0 /\ energy[u] > energy[v]
             THEN (REFLUX_NUM * tubes[u][v] * (energy[u] - energy[v])) \div REFLUX_DEN
             ELSE 0

         \* Under FIX_BUGS, cap total outgoing reflux from u to at most energy[u] \div 2
         \* (equivalently each edge transfers at most available donor surplus without overshoot)
         BoundedFlux(u, v) ==
             LET raw == RawFlux(u, v)
                 outRaw == SumSet([w \in CELLS |-> RawFlux(u, w)], CELLS)
                 maxGive == energy[u] \div 2
             IN IF ~FIX_BUGS THEN raw
                ELSE IF outRaw <= maxGive \/ outRaw = 0 THEN raw
                ELSE (raw * maxGive) \div outRaw

         NetReflux(c) ==
             SumSet([u \in CELLS |-> BoundedFlux(u, c)], CELLS)
             - SumSet([v \in CELLS |-> BoundedFlux(c, v)], CELLS)

         \* Energy after reflux (before metabolism cost & clamping)
         eAfterReflux == [c \in CELLS |->
             IF c \in ActiveCells THEN energy[c] + NetReflux(c) ELSE energy[c]]

         \* Apply base metabolism cost = 1 and clamp <= 0 to SPORE
         eFinal == [c \in CELLS |->
             IF c \in ActiveCells THEN
                 IF eAfterReflux[c] <= 1 THEN 0 ELSE Min(MAX_ENERGY, eAfterReflux[c] - 1)
             ELSE energy[c]]

         sFinal == [c \in CELLS |->
             IF c \in ActiveCells /\ eFinal[c] = 0 THEN "SPORE" ELSE state[c]]

         deadNow == {c \in CELLS : exists[c] /\ sFinal[c] = "SPORE"}

         \* Decay tubes on surviving active cells and purge edges to/from dead cells
         tFinal == [u \in CELLS |->
             IF u \in deadNow \/ ~exists[u] THEN ZeroTubeMap
             ELSE [v \in CELLS |->
                 IF v \in deadNow \/ ~exists[v] \/ tubes[u][v] = 0 THEN 0
                 ELSE Max(0, tubes[u][v] - 1)]]

         \* Rule 3c: Pre-existing quarantined spores eligible for sleep-cycle immune amnesty
         amnestyEligible ==
             IF AMNESTY_ENABLED
             THEN {c \in SporeCells : rejects[c] >= QUARANTINE_LIMIT}
             ELSE {}
       IN
       \E amnestied \in SUBSET amnestyEligible :
           /\ (ActiveCells = {} => amnestied # {})
           \* Under pre-fix mode, allow TLC to see intermediate negative energy if reflux overshot
           /\ energy' = IF FIX_BUGS THEN eFinal
                        ELSE [c \in CELLS |->
                            IF c \in ActiveCells /\ eAfterReflux[c] < 0 THEN eAfterReflux[c]
                            ELSE eFinal[c]]
           /\ state'  = sFinal
           /\ rejects' = [c \in CELLS |->
                IF c \in amnestied THEN Max(1, rejects[c] - 1) ELSE rejects[c]]
           /\ trusted' = [c \in CELLS |-> IF sFinal[c] = "SPORE" THEN FALSE ELSE trusted[c]]
           /\ tubes'  = tFinal
           /\ UNCHANGED <<exists, pending>>
           /\ lastBypasses' = {}
           /\ lastMetab' = TRUE

-----------------------------------------------------------------------------
(* Action 6: RunSleepReplay (Rule 4: A -> B -> C compression to A -> C + homeostatic downscaling)
 * Under FIX_BUGS = FALSE: creates bypass w_ac = min(w_ab, w_bc) \div 2 BEFORE downscale,
 *   which can be immediately deleted by Downscale(w_ac) < PRUNE_THRESH (phantom bypass!).
 * Under FIX_BUGS = TRUE: only registers bypasses whose post-downscale weight survives
 *   (>= PRUNE_THRESH) and enforces capacity/pruning cleanly so every counted bypass survives!
 *)

RunSleepReplay ==
    /\ ActiveCells # {}
    /\ LET
         \* Candidate bypasses A -> C via active intermediate B
         BypassWeight(a, c) ==
             LET bridges == {b \in ActiveCells :
                     /\ tubes[a][b] >= BYPASS_MIN_EDGE
                     /\ tubes[b][c] >= BYPASS_MIN_EDGE}
             IN IF a \in ActiveCells /\ c \in ActiveCells
                   /\ a # c /\ OriginOf(a) # OriginOf(c)
                   /\ tubes[a][c] = 0 /\ bridges # {}
                THEN
                   LET rawW == CHOOSE w \in 0..MAX_CAP :
                       \E b \in bridges : w = (Min(tubes[a][b], tubes[b][c]) + 1) \div 2
                       /\ \A b2 \in bridges : ((Min(tubes[a][b2], tubes[b2][c]) + 1) \div 2) <= w
                   IN rawW
                ELSE 0

         \* Step 1: Add candidate bypasses (under FIX_BUGS, require surviving Downscale >= PRUNE_THRESH)
         AddedPairs == {p \in ActiveCells \X ActiveCells :
             LET w == BypassWeight(p[1], p[2])
             IN IF FIX_BUGS THEN Downscale(w) >= PRUNE_THRESH
                ELSE w > 0}

         tWithByp == [a \in CELLS |->
             IF a \notin ActiveCells THEN tubes[a]
             ELSE
                 LET raw == [c \in CELLS |->
                         IF <<a, c>> \in AddedPairs THEN BypassWeight(a, c)
                         ELSE tubes[a][c]]
                 IN IF \E c \in CELLS : <<a, c>> \in AddedPairs
                    THEN EnforceCap(raw, a)
                    ELSE raw]

         \* Step 2: Homeostatic downscale & prune < PRUNE_THRESH
         tDown == [a \in CELLS |->
             IF a \notin ActiveCells THEN tubes[a]
             ELSE [c \in CELLS |->
                 IF tWithByp[a][c] = 0 THEN 0
                 ELSE LET dw == Downscale(tWithByp[a][c])
                      IN IF dw < PRUNE_THRESH THEN 0 ELSE dw]]

         \* Under FIX_BUGS, count only bypasses that actually survived capacity cap & downscaling
         EffectiveBypasses ==
             IF FIX_BUGS THEN {p \in AddedPairs : tDown[p[1]][p[2]] > 0}
             ELSE AddedPairs

         PrunedEdges == {p \in ActiveCells \X CELLS :
             tWithByp[p[1]][p[2]] > 0 /\ tDown[p[1]][p[2]] = 0}
       IN
       /\ tubes' = tDown
       /\ lastBypasses' = EffectiveBypasses
       /\ lastMetab' = FALSE
       /\ UNCHANGED <<exists, state, energy, rejects, trusted, pending>>

-----------------------------------------------------------------------------
(* Complete Next-State Relation *)

Next ==
    \/ ProposeChainReadOnly
    \/ ProposeChainLive
    \/ SettleFeedback
    \/ Speciate
    \/ StepMetabolism
    \/ RunSleepReplay

Spec == Init /\ [][Next]_vars /\ WF_vars(SettleFeedback)

-----------------------------------------------------------------------------
(* SAFETY INVARIANTS (Checked in EVERY reachable state) *)

TypeOK ==
    /\ \A c \in CELLS : exists[c] \in BOOLEAN
    /\ \A c \in CELLS : state[c] \in {"ACTIVE", "SPORE"}
    /\ \A c \in CELLS : energy[c] \in 0..MAX_ENERGY   \* Catches negative energy overshoot!
    /\ \A c \in CELLS : rejects[c] \in 0..MAX_REJECTS
    /\ \A c \in CELLS : trusted[c] \in BOOLEAN
    /\ \A c \in CELLS, t \in CELLS : tubes[c][t] \in 0..MAX_CAP
    /\ Len(pending) \in 0..1

\* 1. Dormant SPORE cells MUST have zero energy, no peripheral tolerance, and zero outgoing OR incoming tubes
SporePurityInv ==
    \A c \in SporeCells :
        /\ energy[c] = 0
        /\ ~trusted[c]
        /\ OutTubes(c) = {}
        /\ \A u \in ExistingCells : tubes[u][c] = 0

\* 2. No self-loops and no same-origin sibling loops
NoSelfOrSiblingLoopsInv ==
    \A u \in ExistingCells : \A v \in OutTubes(u) :
        /\ exists[v]
        /\ u # v
        /\ OriginOf(u) # OriginOf(v)

\* 3. Physarum homeostatic capacity & degree bounds
TubeCapacityAndDegreeInv ==
    \A c \in ExistingCells :
        /\ OutWeight(c) <= MAX_CAP
        /\ Cardinality(OutTubes(c)) <= MAX_DEGREE

\* 4. Clonal speciation cap per origin
ActiveCloneCapInv ==
    \A o \in ORIGINS : Cardinality(ActiveSiblings(o)) <= MAX_CLONES

\* 5. No Phantom Bypasses: every bypass reported by last RunSleepReplay actually exists in tubes
NoPhantomBypassInv ==
    \A p \in lastBypasses : tubes[p[1]][p[2]] >= PRUNE_THRESH

\* 6. Active T-Cell Apoptosis: no chronic offender (>= MAX_REJECTS net rejections) remains ACTIVE
ActiveChronicOffenderInv ==
    \A c \in ActiveCells : rejects[c] < MAX_REJECTS

Safety ==
    /\ TypeOK
    /\ SporePurityInv
    /\ NoSelfOrSiblingLoopsInv
    /\ TubeCapacityAndDegreeInv
    /\ ActiveCloneCapInv
    /\ NoPhantomBypassInv
    /\ ActiveChronicOffenderInv

-----------------------------------------------------------------------------
(* ACTION & TEMPORAL PROPERTIES *)

\* 6. Adaptive Immune Quarantine: a SPORE with rejects >= QUARANTINE_LIMIT NEVER re-activates
ImmuneQuarantineAction ==
    \A c \in CELLS :
        (exists[c] /\ state[c] = "SPORE" /\ rejects[c] >= QUARANTINE_LIMIT)
        => (state'[c] = "SPORE" /\ energy'[c] = 0)

\* 7. Read-Only Evaluation Immutability: guaranteed structurally by ProposeChainReadOnly
\*    and verified via SettleFeedback rejecting any readOnly trace without mutating swarm state.

\* 8. Energy Conservation / Non-Creation during Speciate and StepMetabolism
EnergyConservationAction ==
    /\ (exists' # exists) => (TotalEnergy' = TotalEnergy)
    /\ lastMetab' => (TotalEnergy' <= TotalEnergy)

\* 9. Rule 3c Immune Amnesty Floor: sleep-cycle amnesty decays quarantined spores strictly by
\*    at most 1 strike per tick toward probation floor 1 (never 0, never increasing) while staying SPORE
AmnestyFloorAction ==
    \A c \in CELLS :
        (lastMetab' /\ exists[c] /\ state[c] = "SPORE" /\ rejects[c] >= QUARANTINE_LIMIT)
        => (
            /\ state'[c] = "SPORE"
            /\ energy'[c] = 0
            /\ rejects'[c] >= Max(1, rejects[c] - 1)
            /\ rejects'[c] <= rejects[c]
        )

ActionProperties ==
    [][ImmuneQuarantineAction /\ EnergyConservationAction /\ AmnestyFloorAction]_vars

StateView == <<exists, state, energy, rejects, trusted, tubes, pending>>

\* 9. Liveness: quarantined spores stay dormant forever; pending traces eventually settle
LivenessQuarantine ==
    \A c \in CELLS :
        []((exists[c] /\ state[c] = "SPORE" /\ rejects[c] >= QUARANTINE_LIMIT) => [](state[c] = "SPORE"))

LivenessSettlement ==
    [](Len(pending) = 1 => <>(Len(pending) = 0))

Symmetry == Permutations(ORIGINS)

=============================================================================
