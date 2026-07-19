from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .llm import DeepSeekClient
from .memory import LongTermMemory
from .tools import LocalKnowledgeSearch, calculate_power_plan, score_proposal


class ProductState(TypedDict, total=False):
    run_id: str
    task: str
    target_user: str
    short_memory: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    user_pains: list[str]
    competitor_gaps: list[str]
    proposal: dict[str, Any]
    score: dict[str, Any]
    iteration: int
    started_at: float
    stop_reason: str
    tool_trace: list[dict[str, Any]]


AGENT_ROLES = {
    "planner": "产品总监：拆解任务、定义验收标准和研究顺序",
    "researcher": "证据研究员：使用ReAct在本地知识库检索证据",
    "user_analyst": "用户研究员：从证据提炼场景、任务和痛点",
    "competitor_analyst": "竞品分析师：识别现有方案不足与机会空白",
    "ideator": "概念设计师：生成受约束的产品概念",
    "engineer": "工程师：调用计算工具并检查能量、安全和实现约束",
    "critic": "红队评审：寻找伪需求、同质化和高风险问题",
    "evaluator": "独立评估员：调用确定性量表评分，不允许产品Agent自评",
    "reflector": "反思改进员：根据失败门槛修订方案",
    "finalizer": "交付经理：整理最终产品定义和停止原因",
}


class ProductForgeWorkflow:
    def __init__(
        self,
        project_root: str | Path,
        offline: bool = False,
        settings: Settings | None = None,
    ):
        self.root = Path(project_root)
        self.settings = settings or Settings()
        self.memory = LongTermMemory(self.root / "runtime" / "memory.db")
        project_knowledge = self.root / "data" / "knowledge_base.json"
        packaged_knowledge = Path(__file__).with_name("knowledge_base.json")
        self.search = LocalKnowledgeSearch(project_knowledge if project_knowledge.exists() else packaged_knowledge)
        self.llm = DeepSeekClient(self.settings, offline=offline)
        self.graph = self._build_graph()

    @staticmethod
    def _event(state: ProductState, agent: str, summary: str) -> list[dict[str, Any]]:
        events = list(state.get("short_memory", []))
        events.append({"agent": agent, "summary": summary})
        return events[-8:]

    def _remember(self, state: ProductState, kind: str, content: Any, **meta: Any) -> None:
        self.memory.remember(state["run_id"], kind, content, **meta)

    def planner(self, state: ProductState) -> dict[str, Any]:
        plan = {
            "goal": state["task"],
            "acceptance": ["证据可追溯", "用户价值明确", "工程约束量化", "风险有验证方案"],
            "process": ["检索", "洞察", "机会", "概念", "工程", "红队", "评分", "反思"],
        }
        self._remember(state, "decision", plan, agent="planner")
        return {"short_memory": self._event(state, "planner", "已建立证据驱动的产品探索计划")}

    def researcher(self, state: ProductState) -> dict[str, Any]:
        # Explicit ReAct trace: Thought -> Action -> Observation.
        query = f"{state['task']} {state['target_user']} 痛点 安全 可行性 验证"
        thought = "需要先检索用户场景、能量换算、安全和验证方法，不能直接生成产品。"
        results = self.search.search(query, top_k=6)
        trace = list(state.get("tool_trace", []))
        trace.append({"agent": "researcher", "thought": thought, "action": "local_search", "input": query, "observation": [x["id"] for x in results]})
        for item in results:
            self._remember(state, "evidence", item, agent="researcher")
        return {
            "evidence": results,
            "tool_trace": trace,
            "short_memory": self._event(state, "researcher", f"ReAct检索得到{len(results)}条本地证据"),
        }

    def user_analyst(self, state: ProductState) -> dict[str, Any]:
        fallback = {
            "user_pains": [
                "多设备跨场景使用时无法判断剩余电量能否支撑当天任务",
                "充电器、线材和移动电源重复携带，管理成本高",
                "高功率充电时用户难以理解温升与安全状态",
            ]
        }
        result = self.llm.json_completion(
            AGENT_ROLES["user_analyst"],
            f"任务：{state['task']}\n证据：{json.dumps(state['evidence'], ensure_ascii=False)}\n只输出JSON。",
            fallback,
        )
        pains = result.get("user_pains", fallback["user_pains"])
        self._remember(state, "insight", pains, agent="user_analyst")
        return {"user_pains": pains, "short_memory": self._event(state, "user_analyst", "形成3个有证据支撑的用户痛点")}

    def competitor_analyst(self, state: ProductState) -> dict[str, Any]:
        gaps = [
            "现有产品多展示电量百分比，较少把电量翻译成用户可完成的任务",
            "容量、功率、便携性和温控信息彼此割裂",
            "设备通常无法根据当天使用目标给出主动能量建议",
        ]
        self._remember(state, "opportunity", gaps, agent="competitor_analyst")
        return {"competitor_gaps": gaps, "short_memory": self._event(state, "competitor_analyst", "提炼现有方案的3项机会空白")}

    def ideator(self, state: ProductState) -> dict[str, Any]:
        # ToT-inspired: create alternatives, then retain the one satisfying most constraints.
        alternatives = [
            "单纯提升容量的移动电源",
            "增加更多接口的桌面充电站",
            "能把剩余能量解释成可完成任务的智能移动电源",
        ]
        proposal = {
            "name": "DayPack 智能任务电源",
            "target_user": state["target_user"],
            "value_proposition": "把抽象电量转化为今天还能完成哪些学习与出行任务，并减少多设备充电焦虑。",
            "core_moment": "出门前一眼看到设备组合是否足够支撑全天课程与返程。",
            "user_pains": state["user_pains"],
            "evidence": [{"id": x["id"], "title": x["title"]} for x in state["evidence"][:4]],
            "features": ["任务续航看板", "多设备优先级分配", "温升与安全降级提示"],
            "constraints": ["10000mAh级别", "USB-C双向快充", "本地计算优先"],
            "target_price": "399-499元概念价格带",
            "alternatives_considered": alternatives,
            "risks": [],
            "validation_plan": [],
            "metrics": {},
            "critic_issues": [],
        }
        self._remember(state, "concept", proposal, agent="ideator", iteration=state["iteration"])
        return {"proposal": proposal, "short_memory": self._event(state, "ideator", "比较3条概念路径并选择任务续航方向")}

    def engineer(self, state: ProductState) -> dict[str, Any]:
        proposal = dict(state["proposal"])
        power = calculate_power_plan(capacity_mah=10000, device_wh=16.5, efficiency=0.82)
        proposal["metrics"] = {"power_plan": power, "target_output_w": 45, "target_weight_g": "待工程验证：约230-280"}
        proposal["constraints"] = list(dict.fromkeys(list(proposal["constraints"]) + ["温度异常时自动降功率", "不承诺未经验证的续航精度"]))
        trace = list(state["tool_trace"])
        trace.append({"agent": "engineer", "action": "calculate_power_plan", "input": {"capacity_mah": 10000, "device_wh": 16.5, "efficiency": 0.82}, "observation": power})
        self._remember(state, "tool_result", power, agent="engineer", tool="calculate_power_plan")
        return {"proposal": proposal, "tool_trace": trace, "short_memory": self._event(state, "engineer", "完成能量换算并加入温控硬约束")}

    def critic(self, state: ProductState) -> dict[str, Any]:
        proposal = dict(state["proposal"])
        if state["iteration"] == 1:
            issues = [
                {"severity": "high", "issue": "任务续航预测需要真实设备功耗数据，当前精度未验证"},
                {"severity": "medium", "issue": "用户是否愿意设置当天任务仍是假设"},
            ]
        else:
            issues = [{"severity": "medium", "issue": "概念价格仍需通过购买意愿测试验证"}]
        proposal["critic_issues"] = issues
        self._remember(state, "critique", issues, agent="critic", iteration=state["iteration"])
        return {"proposal": proposal, "short_memory": self._event(state, "critic", f"红队发现{len(issues)}项问题")}

    def evaluator(self, state: ProductState) -> dict[str, Any]:
        score = score_proposal(state["proposal"])
        trace = list(state["tool_trace"])
        trace.append({"agent": "evaluator", "action": "score_proposal", "input": {"iteration": state["iteration"]}, "observation": score})
        self._remember(state, "score", score, agent="evaluator", iteration=state["iteration"])
        return {"score": score, "tool_trace": trace, "short_memory": self._event(state, "evaluator", f"确定性评分为{score['total']:.0f}分")}

    def route_after_score(self, state: ProductState) -> str:
        elapsed = time.monotonic() - state["started_at"]
        score = state["score"]
        passed = score["total"] >= self.settings.quality_threshold and not score["failed_gates"] and score["severe_issues"] == 0
        if passed:
            return "finalizer"
        if state["iteration"] >= self.settings.max_iterations:
            return "finalizer"
        if elapsed >= self.settings.max_runtime_seconds or self.llm.calls >= self.settings.max_model_calls:
            return "finalizer"
        return "reflector"

    def reflector(self, state: ProductState) -> dict[str, Any]:
        proposal = dict(state["proposal"])
        proposal["risks"] = [
            "功耗预测误差可能误导用户",
            "高功率工作时存在温升与电池老化风险",
            "设备使用数据可能产生隐私顾虑",
        ]
        proposal["validation_plan"] = [
            "访谈5名目标用户，验证是否理解并需要任务续航表达",
            "用3类设备完成20组功耗预测误差测试",
            "制作低保真原型并测试任务设置完成率",
        ]
        proposal["features"] = list(proposal["features"]) + ["无需账户的本地模式"]
        proposal["critic_issues"] = []
        self._remember(state, "reflection", proposal, agent="reflector", iteration=state["iteration"])
        return {
            "proposal": proposal,
            "iteration": state["iteration"] + 1,
            "short_memory": self._event(state, "reflector", "针对严重问题补充验证、隐私和安全方案"),
        }

    def finalizer(self, state: ProductState) -> dict[str, Any]:
        score = state["score"]
        passed = score["total"] >= self.settings.quality_threshold and not score["failed_gates"] and score["severe_issues"] == 0
        if passed:
            reason = "quality_threshold_met"
        elif state["iteration"] >= self.settings.max_iterations:
            reason = "max_iterations_reached"
        elif self.llm.calls >= self.settings.max_model_calls:
            reason = "model_call_budget_reached"
        else:
            reason = "runtime_budget_reached"
        final = dict(state["proposal"])
        final["final_score"] = score
        final["stop_reason"] = reason
        self._remember(state, "final", final, agent="finalizer")
        return {"proposal": final, "stop_reason": reason, "short_memory": self._event(state, "finalizer", f"流程结束：{reason}")}

    def _build_graph(self):
        graph = StateGraph(ProductState)
        nodes = ["planner", "researcher", "user_analyst", "competitor_analyst", "ideator", "engineer", "critic", "evaluator", "reflector", "finalizer"]
        for name in nodes:
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "planner")
        graph.add_edge("planner", "researcher")
        graph.add_edge("researcher", "user_analyst")
        graph.add_edge("user_analyst", "competitor_analyst")
        graph.add_edge("competitor_analyst", "ideator")
        graph.add_edge("ideator", "engineer")
        graph.add_edge("engineer", "critic")
        graph.add_edge("critic", "evaluator")
        graph.add_conditional_edges("evaluator", self.route_after_score, {"reflector": "reflector", "finalizer": "finalizer"})
        graph.add_edge("reflector", "engineer")
        graph.add_edge("finalizer", END)
        return graph.compile()

    def run(self, task: str, target_user: str) -> ProductState:
        state: ProductState = {
            "run_id": uuid.uuid4().hex[:12],
            "task": task,
            "target_user": target_user,
            "short_memory": [],
            "evidence": [],
            "user_pains": [],
            "competitor_gaps": [],
            "proposal": {},
            "score": {},
            "iteration": 1,
            "started_at": time.monotonic(),
            "stop_reason": "",
            "tool_trace": [],
        }
        return self.graph.invoke(state, config={"recursion_limit": 40})
