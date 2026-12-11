#!/usr/bin/env python3
"""Integration test: verify all components work together after agent modifications."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path


def test_imports():
    """Test that all modules can be imported."""
    print("[1/6] Testing imports...")
    modules = [
        "evo_skill_graph",
        "evo_skill_graph.types",
        "evo_skill_graph.graph",
        "evo_skill_graph.benchmark",
        "evo_skill_graph.retrievers",
        "evo_skill_graph.execution",
        "evo_skill_graph.run_experiment",
    ]
    for mod in modules:
        try:
            __import__(mod)
            print(f"  ✓ {mod}")
        except Exception as e:
            print(f"  ✗ {mod}: {e}")
            traceback.print_exc()
            return False
    return True


def test_benchmark():
    """Test benchmark generation."""
    print("\n[2/6] Testing benchmark generation...")
    from evo_skill_graph.benchmark import build_synthetic_benchmark
    try:
        bench = build_synthetic_benchmark(library_size=100, tasks_per_split=50, seed=42)
        print(f"  Skills: {len(bench.skills)}")
        print(f"  Executors: {len(bench.executors)}")
        print(f"  Train tasks: {len(bench.train_tasks)}")
        print(f"  Test tasks: {len(bench.test_tasks)}")
        assert len(bench.skills) >= 50, f"Too few skills: {len(bench.skills)}"
        assert len(bench.train_tasks) > 0, "No train tasks"
        print("  ✓ Benchmark OK")
        return True
    except Exception as e:
        print(f"  ✗ Benchmark failed: {e}")
        traceback.print_exc()
        return False


def test_retrievers():
    """Test all retrievers."""
    print("\n[3/6] Testing retrievers...")
    from evo_skill_graph.benchmark import build_synthetic_benchmark
    from evo_skill_graph.graph import SkillGraph
    from evo_skill_graph.retrievers import build_retriever

    bench = build_synthetic_benchmark(library_size=80, tasks_per_split=20, seed=42)
    graph = SkillGraph.from_skills(bench.skills)
    task = bench.train_tasks[0]

    methods = ["vector", "gos", "grasp", "skillmas_lite", "fcsg"]
    for m in methods:
        try:
            r = build_retriever(m, budget=5)
            selected, assignments = r.retrieve(task, graph, bench.executors)
            print(f"  ✓ {m}: selected {len(selected)} skills")
        except Exception as e:
            print(f"  ✗ {m}: {e}")
            traceback.print_exc()
            return False
    return True


def test_graph_updates():
    """Test graph update mechanisms."""
    print("\n[4/6] Testing graph updates...")
    from evo_skill_graph.benchmark import build_synthetic_benchmark
    from evo_skill_graph.graph import SkillGraph
    from evo_skill_graph.types import Diagnosis

    bench = build_synthetic_benchmark(library_size=80, tasks_per_split=20, seed=42)
    graph = SkillGraph.from_skills(bench.skills)

    # Test success update
    skill_ids = [s.skill_id for s in bench.skills[:3]]
    assignments = {sid: "exec_general" for sid in skill_ids}
    try:
        graph.update_from_success(skill_ids, assignments, 1.0)
        print("  ✓ update_from_success")
    except Exception as e:
        print(f"  ✗ update_from_success: {e}")
        traceback.print_exc()
        return False

    # Test diagnosis updates
    diagnoses = [
        Diagnosis("skill_conflict", skill_ids[0], skill_ids[1], reason="test"),
        Diagnosis("redundant_substitute", skill_ids[0], skill_ids[1], reason="test"),
        Diagnosis("executor_mismatch", skill_ids[0], executor_id="exec_general", reason="test"),
    ]
    for d in diagnoses:
        try:
            graph.update_from_diagnosis(d)
            print(f"  ✓ update_from_diagnosis({d.failure_type})")
        except Exception as e:
            print(f"  ✗ update_from_diagnosis({d.failure_type}): {e}")
            traceback.print_exc()
            return False
    return True


def test_simulation():
    """Test full simulation loop."""
    print("\n[5/6] Testing simulation loop...")
    from evo_skill_graph.benchmark import build_synthetic_benchmark
    from evo_skill_graph.execution import Simulator, OracleDiagnoser
    from evo_skill_graph.graph import SkillGraph
    from evo_skill_graph.retrievers import build_retriever

    bench = build_synthetic_benchmark(library_size=80, tasks_per_split=20, seed=42)
    simulator = Simulator({s.skill_id: s for s in bench.skills})
    diagnoser = OracleDiagnoser()

    graph = SkillGraph.from_skills(bench.skills)
    retriever = build_retriever("fcsg", budget=5)

    success_count = 0
    for task in bench.train_tasks[:10]:
        selected, assignments = retriever.retrieve(task, graph, bench.executors)
        trace = simulator.execute("fcsg", 0, task, selected, assignments)
        if trace.success:
            success_count += 1
            graph.update_from_success(selected, assignments, trace.reward)
        else:
            for d in diagnoser.diagnose(trace):
                graph.update_from_diagnosis(d)

    print(f"  Success: {success_count}/10")
    print(f"  Negative edges: {sum(1 for _, _, d in graph.graph.edges(data=True) if d.get('type') in {'conflicts_with', 'substitutes'})}")
    print("  ✓ Simulation OK")
    return True


def test_experiment_runner():
    """Test the experiment runner on a tiny config."""
    print("\n[6/6] Testing experiment runner (mini)...")
    import subprocess
    from pathlib import Path

    outdir = Path("runs/integration_test")
    result = subprocess.run(
        [
            sys.executable, "-m", "evo_skill_graph.run_experiment",
            "--rounds", "2",
            "--tasks-per-round", "20",
            "--library-size", "60",
            "--seed", "42",
            "--outdir", str(outdir),
            "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    if result.returncode != 0:
        print(f"  ✗ Experiment failed (exit {result.returncode})")
        print(f"  STDERR: {result.stderr[-500:]}")
        return False

    # Check output files
    expected = ["metrics.csv", "eval_metrics.csv", "summary.json", "traces.jsonl"]
    for f in expected:
        path = outdir / f
        if not path.exists():
            print(f"  ✗ Missing output: {f}")
            return False
        print(f"  ✓ {f} exists")

    print("  ✓ Experiment runner OK")
    return True


def main():
    print("=" * 60)
    print(" EvoSkillGraph Integration Test")
    print("=" * 60)

    # Change to project directory
    project_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(project_dir / "src"))
    import os
    os.chdir(project_dir)

    tests = [
        test_imports,
        test_benchmark,
        test_retrievers,
        test_graph_updates,
        test_simulation,
        test_experiment_runner,
    ]

    results = []
    for test in tests:
        try:
            result = test()
        except Exception as e:
            print(f"  ✗ CRASH: {e}")
            traceback.print_exc()
            result = False
        results.append(result)

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f" Results: {passed}/{total} passed")

    if all(results):
        print(" ✅ ALL TESTS PASSED")
    else:
        print(" ❌ SOME TESTS FAILED")
        for i, (test, result) in enumerate(zip(tests, results)):
            status = "✅" if result else "❌"
            print(f"  {status} {test.__name__}")

    print("=" * 60)
    return all(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
