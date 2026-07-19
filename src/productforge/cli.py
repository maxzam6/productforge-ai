from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .workflow import AGENT_ROLES, ProductForgeWorkflow


def main() -> None:
    parser = argparse.ArgumentParser(description="ProductForge AI multi-agent product definition lab")
    parser.add_argument("--task", default="设计一款适合大学生全天学习与出行的移动充电产品")
    parser.add_argument("--target-user", default="同时携带手机、平板和耳机的大学生")
    parser.add_argument("--online", action="store_true", help="Use DeepSeek API; otherwise run deterministic offline demo")
    parser.add_argument("--output", default="output/demo_result.json")
    args = parser.parse_args()

    source_root = Path(__file__).resolve().parents[2]
    configured_root = os.getenv("PRODUCTFORGE_HOME")
    if configured_root:
        root = Path(configured_root).expanduser().resolve()
    elif (Path.cwd() / "data" / "knowledge_base.json").exists():
        root = Path.cwd()
    elif (source_root / "data" / "knowledge_base.json").exists():
        root = source_root
    else:
        root = Path.cwd()
    workflow = ProductForgeWorkflow(root, offline=not args.online)
    result = workflow.run(args.task, args.target_user)

    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in result.items() if k != "started_at"}
    serializable["agent_roles"] = AGENT_ROLES
    serializable["model_mode"] = "online" if args.online and workflow.settings.api_key else "offline"
    serializable["long_term_memory_records"] = workflow.memory.count()
    output.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Run ID: {result['run_id']}")
    print(f"Agents: {len(AGENT_ROLES)}")
    print(f"Iteration: {result['iteration']}")
    print(f"Score: {result['score']['total']}")
    print(f"Stop reason: {result['stop_reason']}")
    print(f"Result: {output}")


if __name__ == "__main__":
    main()
