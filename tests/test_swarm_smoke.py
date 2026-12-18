"""Smoke tests verifying the 4 local rules and emergent behaviors of AHS."""

import unittest

from ahs import AlluvialHolobiontSwarm, CellState, QueryPulse, models


class AlluvialHolobiontSwarmSmokeTests(unittest.TestCase):
    def test_residual_subcontracting_prefers_complementary_holobiont(self) -> None:
        swarm = AlluvialHolobiontSwarm()
        # Two redundant chunks on axis 0, one complementary chunk on axis 1
        swarm.release_document("concept_a1", "Core theory v1", [1.0, 0.0, 0.0])
        swarm.release_document("concept_a2", "Core theory duplicate", [0.99, 0.05, 0.0])
        swarm.release_document("exception_b", "Edge-case exception rule", [0.0, 1.0, 0.0])

        chain = swarm.dispatch_query(QueryPulse([0.75, 0.66, 0.0], budget=1.0), max_hops=2)
        picked_ids = [c.cell_id for c in chain]

        self.assertEqual(len(picked_ids), 2)
        self.assertIn("exception_b", picked_ids)
        # Should NOT pick both redundant concept chunks
        self.assertFalse("concept_a1" in picked_ids and "concept_a2" in picked_ids)

    def test_receptor_drifts_toward_query_while_core_remains_immutable(self) -> None:
        swarm = AlluvialHolobiontSwarm()
        cell = swarm.release_document("doc_legacy", "Foundational architecture principle", [1.0, 0.0, 0.0])
        original_core = list(cell.core_vec)

        drifted_query = [0.65, 0.76, 0.0]
        before_align = models.dot(cell.receptor_vec, models.normalize(drifted_query))
        swarm.dispatch_query(QueryPulse(drifted_query, budget=1.2))
        after_align = models.dot(cell.receptor_vec, models.normalize(drifted_query))

        self.assertEqual(cell.core_vec.tolist(), original_core)
        self.assertGreater(after_align, before_align)

    def test_sporulation_and_canopy_gap_superbloom(self) -> None:
        swarm = AlluvialHolobiontSwarm(base_metabolism=0.35)
        legacy = swarm.release_document("legacy_incident", "2021 failover runbook", [0.0, 0.0, 1.0], initial_energy=0.3)

        # Starve into dormant spore
        swarm.step_metabolism()
        self.assertEqual(legacy.state, CellState.SPORE)

        # Unsatisfied query along axis 2 penetrates canopy gap and germinates the spore
        chain = swarm.dispatch_query(QueryPulse([0.0, 0.0, 1.0], budget=1.0))
        self.assertEqual(legacy.state, CellState.ACTIVE)
        self.assertEqual([c.cell_id for c in chain], ["legacy_incident"])

    def test_sleep_replay_forms_direct_bypass(self) -> None:
        swarm = AlluvialHolobiontSwarm()
        a = swarm.release_document("a", "Topic A", [1.0, 0.0, 0.0])
        b = swarm.release_document("b", "Bridge B", [0.0, 1.0, 0.0])
        swarm.release_document("c", "Topic C", [0.0, 0.0, 1.0])

        a.tubes["b"] = 0.6
        b.tubes["c"] = 0.6

        created = swarm.run_sleep_replay()
        self.assertEqual(created, 1)
        self.assertIn("c", a.tubes)


if __name__ == "__main__":
    unittest.main()
