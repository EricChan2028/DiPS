from __future__ import annotations

from .types import Diagnosis, ExecutionTrace, Skill, Task


class Simulator:
    def __init__(self, skill_map: dict[str, Skill]):
        self.skill_map = skill_map

    def execute(
        self,
        method: str,
        round_idx: int,
        task: Task,
        selected: list[str],
        assignments: dict[str, str],
    ) -> ExecutionTrace:
        selected_set = set(selected)
        # Negative relations are task-scoped.  Skill metadata identifies the
        # relation type, while Task.forbidden_pairs states whether that pair
        # is invalid in this task.  Earlier code ignored forbidden_pairs and
        # therefore made every declared library relation globally active,
        # defeating relational-prevalence experiments.
        forbidden = {
            frozenset((src, dst))
            for src, dst in task.forbidden_pairs
            if src != dst
        }

        def is_forbidden(src: str, dst: str) -> bool:
            return frozenset((src, dst)) in forbidden

        missing_required = [sid for sid in task.required_skills if sid not in selected_set]
        if missing_required:
            for missing in missing_required:
                for sid in selected:
                    if not is_forbidden(sid, missing):
                        continue
                    if missing in self.skill_map[sid].conflicts or sid in self.skill_map[missing].conflicts:
                        return self._trace(method, round_idx, task, selected, assignments, "skill_conflict", {"src": sid, "dst": missing})
                    if missing in self.skill_map[sid].substitutes or sid in self.skill_map[missing].substitutes:
                        return self._trace(method, round_idx, task, selected, assignments, "redundant_substitute", {"src": sid, "dst": missing})
            return self._trace(method, round_idx, task, selected, assignments, "missing_required", {"missing": missing_required})

        for sid in list(selected):
            for prereq in self.skill_map[sid].prerequisites:
                if prereq not in selected_set:
                    return self._trace(method, round_idx, task, selected, assignments, "missing_prerequisite", {"skill": sid, "prereq": prereq})

        for i, src in enumerate(selected):
            src_conflicts = set(self.skill_map[src].conflicts)
            src_subs = set(self.skill_map[src].substitutes)
            for dst in selected[i + 1 :]:
                if not is_forbidden(src, dst):
                    continue
                if dst in src_conflicts:
                    return self._trace(method, round_idx, task, selected, assignments, "skill_conflict", {"src": src, "dst": dst})
                if src in self.skill_map[dst].conflicts:
                    return self._trace(method, round_idx, task, selected, assignments, "skill_conflict", {"src": dst, "dst": src})
                if dst in src_subs:
                    return self._trace(method, round_idx, task, selected, assignments, "redundant_substitute", {"src": src, "dst": dst})
                if src in self.skill_map[dst].substitutes:
                    return self._trace(method, round_idx, task, selected, assignments, "redundant_substitute", {"src": dst, "dst": src})

        for sid in task.required_skills:
            expected = self.skill_map[sid].preferred_executor
            if expected and assignments.get(sid) != expected:
                return self._trace(method, round_idx, task, selected, assignments, "executor_mismatch", {"skill": sid, "expected": expected, "got": assignments.get(sid)})

        reward = 1.0 - 0.02 * max(0, len(selected) - len(task.required_skills))
        return ExecutionTrace(method, round_idx, task.task_id, selected, assignments, True, None, {}, reward, self._token_cost(selected), template=getattr(task, "template", ""))

    def _trace(self, method: str, round_idx: int, task: Task, selected: list[str], assignments: dict[str, str], failure_type: str, detail: dict) -> ExecutionTrace:
        return ExecutionTrace(method, round_idx, task.task_id, selected, assignments, False, failure_type, detail, 0.0, self._token_cost(selected), template=getattr(task, "template", ""))

    @staticmethod
    def _token_cost(selected: list[str]) -> int:
        return 120 + 80 * len(selected)


class OracleDiagnoser:
    def diagnose(self, trace: ExecutionTrace) -> list[Diagnosis]:
        ft = trace.failure_type
        d = trace.failure_detail
        if ft == "missing_prerequisite":
            return [Diagnosis(ft, d.get("prereq"), d.get("skill"), reason="oracle prerequisite failure")]
        if ft == "missing_required":
            return [Diagnosis(ft, missing, reason="oracle missing required skill") for missing in d.get("missing", [])]
        if ft == "skill_conflict":
            return [Diagnosis(ft, d.get("src"), d.get("dst"), reason="oracle conflict failure")]
        if ft == "redundant_substitute":
            return [Diagnosis(ft, d.get("src"), d.get("dst"), reason="oracle substitute failure")]
        if ft == "executor_mismatch":
            return [Diagnosis(ft, d.get("skill"), executor_id=d.get("got"), reason="oracle executor mismatch")]
        return []
