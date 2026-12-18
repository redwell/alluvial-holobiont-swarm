"""Reference prototype of the 4 local rules of Alluvial Holobiont Swarm."""

from __future__ import annotations

from typing import Dict, List

from .models import CellState, KnowledgeCell, QueryPulse, Vector, dot, norm, normalize


class AlluvialHolobiontSwarm:
    """Decentralized swarm space without static global re-indexing."""

    def __init__(
        self,
        drift_lr: float = 0.28,
        gause_repulsion: float = 0.14,
        honesty_spring: float = 0.08,
        base_metabolism: float = 0.05,
        congestion_rent: float = 0.12,
        germination_threshold: float = 0.35,
    ) -> None:
        self.cells: Dict[str, KnowledgeCell] = {}
        self.drift_lr = drift_lr
        self.gause_repulsion = gause_repulsion
        self.honesty_spring = honesty_spring
        self.base_metabolism = base_metabolism
        self.congestion_rent = congestion_rent
        self.germination_threshold = germination_threshold

    def release_document(self, cell_id: str, content: str, core_vec: Vector, initial_energy: float = 0.9) -> KnowledgeCell:
        """O(1) zero-index onboarding: drop a high-motility cell into the plain."""
        cell = KnowledgeCell(
            cell_id=cell_id,
            content=content,
            core_vec=core_vec,
            motility=1.0,
            energy=initial_energy,
            state=CellState.ACTIVE,
            delta_energy=initial_energy,
        )
        self.cells[cell_id] = cell
        return cell

    def dispatch_query(self, pulse: QueryPulse, max_hops: int = 3) -> List[KnowledgeCell]:
        """Rule 1 & Rule 2: Residual subcontracting chain, shear erosion, and canopy-gap germination."""
        q = list(pulse.vec)
        budget = pulse.budget
        chain: List[KnowledgeCell] = []
        visited: set[str] = set()

        for _ in range(max_hops):
            if budget < 0.08 or norm(q) < 1e-6:
                break

            best_cell: KnowledgeCell | None = None
            best_score = 0.18  # Canopy absorption threshold

            active_candidates = [c for c in self.cells.values() if c.state == CellState.ACTIVE and c.cell_id not in visited]
            prev = chain[-1] if chain else None

            for c in active_candidates:
                tube_boost = 1.0 + (prev.tubes.get(c.cell_id, 0.0) if prev else 0.0)
                receptor_match = max(0.0, dot(q, c.receptor_vec))
                core_sufficiency = max(0.0, dot(q, c.core_vec))
                score = tube_boost * (0.6 * receptor_match + 0.4 * core_sufficiency)
                if score > best_score:
                    best_score = score
                    best_cell = c

            if best_cell is None:
                # Canopy Gap: unsatisfied residual percolates to deep Spore Bank!
                germinated = self._percolate_to_spores(q, budget)
                if germinated:
                    best_cell = germinated[0]
                else:
                    break

            # Absorb satisfied core component & compute residual query (Rule 1)
            sufficiency = max(0.0, dot(q, best_cell.core_vec))
            payout = budget * max(0.2, sufficiency)
            best_cell.energy += payout
            best_cell.delta_energy += payout

            # Fluvial shear stress & receptor drift (Rule 2)
            shear = 1.0 - max(-1.0, min(1.0, dot(q, best_cell.receptor_vec)))
            best_cell.motility = min(1.0, best_cell.motility + 0.25 * shear)
            self._update_receptor(best_cell, q, payout)

            if prev is not None:
                old_w = prev.tubes.get(best_cell.cell_id, 0.0)
                prev.tubes[best_cell.cell_id] = min(2.0, old_w + 0.35 * (1.0 + 0.5 * old_w))

            chain.append(best_cell)
            visited.add(best_cell.cell_id)

            residual = [qk - sufficiency * kk for qk, kk in zip(q, best_cell.core_vec)]
            if norm(residual) < 0.15:
                break
            q = normalize(residual)
            budget *= 0.65

        return chain

    def _update_receptor(self, cell: KnowledgeCell, q: Vector, payout: float) -> None:
        """Rule 2: Three-force receptor plasticity (demand pull - Gause repulsion - honesty spring)."""
        dim = len(cell.receptor_vec)
        repulsion = [0.0] * dim
        for other in self.cells.values():
            if other.cell_id == cell.cell_id or other.state != CellState.ACTIVE:
                continue
            overlap = dot(cell.receptor_vec, other.receptor_vec)
            if overlap > 0.75:
                weight = overlap - 0.75
                for d in range(dim):
                    repulsion[d] += weight * (other.receptor_vec[d] - cell.receptor_vec[d])

        updated = [
            cell.receptor_vec[d]
            + self.drift_lr * payout * (q[d] - cell.receptor_vec[d])
            - self.gause_repulsion * repulsion[d]
            - self.honesty_spring * (cell.receptor_vec[d] - cell.core_vec[d])
            for d in range(dim)
        ]
        cell.receptor_vec = normalize(updated)

    def _percolate_to_spores(self, residual_q: Vector, leaked_budget: float) -> List[KnowledgeCell]:
        """Rule 3b: Canopy-gap superbloom germination of dormant spores."""
        awakened: List[KnowledgeCell] = []
        for c in self.cells.values():
            if c.state == CellState.SPORE and dot(residual_q, c.core_vec) >= self.germination_threshold:
                c.state = CellState.ACTIVE
                c.energy = max(0.6, leaked_budget)
                c.motility = 0.9
                awakened.append(c)
        awakened.sort(key=lambda cell: dot(residual_q, cell.core_vec), reverse=True)
        return awakened

    def step_metabolism(self) -> None:
        """Rule 3a: Mycelial nutrient reflux, congestion rent, and sporulation."""
        active = [c for c in self.cells.values() if c.state == CellState.ACTIVE]

        # Wood-Wide-Web nutrient reflux along mycelial tubes
        for c in active:
            for target_id, weight in list(c.tubes.items()):
                partner = self.cells.get(target_id)
                if partner is None or partner.state != CellState.ACTIVE:
                    del c.tubes[target_id]
                    continue
                flux = 0.08 * weight * (c.energy - partner.energy)
                c.energy -= flux
                partner.energy += flux
                c.tubes[target_id] *= 0.96
                if c.tubes[target_id] < 0.05:
                    del c.tubes[target_id]

        # Base metabolism + local similarity congestion rent
        for c in active:
            crowding = sum(
                max(0.0, dot(c.receptor_vec, o.receptor_vec) - 0.7)
                for o in active
                if o.cell_id != c.cell_id
            )
            c.energy -= self.base_metabolism + self.congestion_rent * crowding
            c.motility *= 0.92
            c.delta_energy *= 0.85
            if c.energy <= 0.0:
                c.energy = 0.0
                c.motility = 0.0
                c.state = CellState.SPORE
                c.tubes.clear()

    def run_sleep_replay(self, prune_threshold: float = 0.12) -> int:
        """Rule 4: Compress multi-hop chains A -> B -> C into direct bypasses A -> C and prune weak noise."""
        bypasses_created = 0
        active = [c for c in self.cells.values() if c.state == CellState.ACTIVE]

        for a in active:
            if a.delta_energy < 0.1:
                continue
            for b_id, w_ab in list(a.tubes.items()):
                b = self.cells.get(b_id)
                if b is None or b.state != CellState.ACTIVE or w_ab < 0.2:
                    continue
                for c_id, w_bc in list(b.tubes.items()):
                    if c_id != a.cell_id and w_bc >= 0.2 and c_id not in a.tubes:
                        a.tubes[c_id] = min(1.5, 0.5 * min(w_ab, w_bc))
                        bypasses_created += 1

        for cell in active:
            for target_id in list(cell.tubes.keys()):
                cell.tubes[target_id] *= 0.85
                if cell.tubes[target_id] < prune_threshold:
                    del cell.tubes[target_id]

        return bypasses_created
