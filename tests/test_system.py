from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from productforge.memory import LongTermMemory
from productforge.tools import LocalKnowledgeSearch, calculate_power_plan, score_proposal
from productforge.workflow import AGENT_ROLES, ProductForgeWorkflow


def test_at_least_four_distinct_agents():
    assert len(AGENT_ROLES) >= 4
    assert len(set(AGENT_ROLES.values())) == len(AGENT_ROLES)


def test_local_search_returns_traceable_evidence():
    search = LocalKnowledgeSearch(ROOT / "data" / "knowledge_base.json")
    results = search.search("大学生 多设备 充电 安全", top_k=3)
    assert len(results) == 3
    assert all(item["id"] and item["source"] for item in results)


def test_power_calculator_validates_and_computes():
    result = calculate_power_plan(10000, 16.5, 0.82)
    assert result["usable_wh"] == 30.34
    assert result["estimated_recharges"] > 1


def test_long_term_memory_survives_reopen(tmp_path):
    db = tmp_path / "memory.db"
    first = LongTermMemory(db)
    first.remember("run-a", "evidence", "大学生多设备充电痛点")
    second = LongTermMemory(db)
    assert second.count("evidence") == 1
    assert second.recall("大学生 充电", kind="evidence")[0]["run_id"] == "run-a"


def test_workflow_has_bounded_quality_loop(tmp_path):
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "data" / "knowledge_base.json").write_text(
        (ROOT / "data" / "knowledge_base.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    workflow = ProductForgeWorkflow(project, offline=True)
    result = workflow.run("设计大学生移动充电产品", "多设备大学生")
    assert result["iteration"] <= workflow.settings.max_iterations
    assert result["stop_reason"] in {"quality_threshold_met", "max_iterations_reached", "model_call_budget_reached", "runtime_budget_reached"}
    assert len(result["tool_trace"]) >= 3
    assert workflow.memory.count() > 0
    assert result["score"]["total"] >= workflow.settings.quality_threshold
    assert result["score"]["severe_issues"] == 0

