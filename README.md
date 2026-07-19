# ProductForge AI

> Evidence-driven product definition with LangGraph, persistent memory, real tools, and bounded reflection loops.

ProductForge AI is a reproducible multi-agent workflow that turns a product brief into a traceable concept proposal. Instead of asking one model to invent an answer, it separates planning, research, user analysis, ideation, engineering review, red teaming, scoring, and reflection into independently defined agents.

The included demo explores a mobile charging concept for university students. It is intentionally backed by a small local knowledge base so the complete workflow can run without network access or an API key.

## Why this project

Many multi-agent demos only rename the same model several times. ProductForge makes the orchestration inspectable:

- 10 agents with distinct responsibilities and prompts.
- Explicit `Thought -> Action -> Observation` research trace.
- Short-term working memory plus cross-run SQLite memory.
- Three executable tools: local retrieval, power calculation, and deterministic scoring.
- Reflection only when quality gates fail.
- Hard limits on iterations, model calls, graph recursion, and runtime.
- Offline deterministic mode and optional DeepSeek API mode.
- Complete tool traces, score changes, and stop reasons in JSON.

## Architecture

```mermaid
flowchart LR
    P[Planner] --> R[Researcher / ReAct]
    R --> U[User Analyst]
    U --> C[Competitor Analyst]
    C --> I[Ideator]
    I --> E[Engineer + Calculator]
    E --> X[Red-team Critic]
    X --> S[Deterministic Evaluator]
    S -->|quality gate failed| F[Reflector]
    F --> E
    S -->|passed or budget exhausted| O[Finalizer]
```

The evaluator does not ask the proposal-generating model to grade itself. A deterministic rubric checks evidence, user value, differentiation, feasibility, business fit, and risk control. A proposal exits successfully only if its total score reaches 75, all hard gates pass, and no high-severity issue remains.

## Quick start

Requirements: Python 3.11 or 3.12.

```bash
git clone <your-repository-url>
cd productforge-ai
python -m pip install -e ".[dev]"
productforge
```

The default command runs locally without an API key and writes:

- `output/demo_result.json`: final state and full tool trace.
- `runtime/memory.db`: persistent SQLite memory.

You can also run directly from the source checkout:

```bash
python run.py
```

## DeepSeek mode

DeepSeek is optional. Never place a real key in source code or `.env.example`.

PowerShell:

```powershell
$env:DEEPSEEK_API_KEY="your-key"
$env:DEEPSEEK_MODEL="deepseek-v4-flash"
productforge --online
```

Bash:

```bash
export DEEPSEEK_API_KEY="your-key"
export DEEPSEEK_MODEL="deepseek-v4-flash"
productforge --online
```

If the API is unavailable, returns invalid JSON, or exceeds the configured call budget, the workflow uses a structured fallback and continues safely.

## Custom tasks

```bash
productforge \
  --task "Design a new consumer electronics product" \
  --target-user "Young professionals who travel every week"
```

Set `PRODUCTFORGE_HOME` if runtime data should be stored outside the current directory.

## Project layout

```text
.
├── .github/workflows/tests.yml
├── data/knowledge_base.json
├── src/productforge/
│   ├── cli.py
│   ├── config.py
│   ├── knowledge_base.json
│   ├── llm.py
│   ├── memory.py
│   ├── tools.py
│   └── workflow.py
├── tests/test_system.py
├── pyproject.toml
├── requirements.txt
└── run.py
```

## Verification

```bash
python -m pytest
```

The test suite verifies:

- unique agent roles and minimum agent count;
- traceable local retrieval;
- validated engineering calculations;
- SQLite persistence across reopened connections;
- bounded reflection and quality-based termination.

The included reference run completed in two iterations. Its first score was 84, but it failed the risk-control gate and retained a high-severity issue. Reflection added validation, privacy, and safety controls; the second evaluation scored 98 and exited with `quality_threshold_met`.

## Security and reproducibility

- API keys are read only from environment variables.
- SQL writes use parameterized queries.
- Runtime databases, outputs, caches, and local `.env` files are ignored by Git.
- The default demo performs no external search and sends no data to a remote service.
- AI-simulated users are not presented as real user research.

## Limitations

The bundled retrieval algorithm and knowledge base are deliberately small and transparent. They demonstrate agent orchestration, not production-grade semantic search. The product score measures structured completeness and configured gates; it does not replace user interviews, engineering certification, or commercial validation.

## License

No open-source license has been selected yet. Add a license only after deciding how others may use, modify, and redistribute the project.
