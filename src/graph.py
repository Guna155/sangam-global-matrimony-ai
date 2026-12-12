"""Multi-agent LangGraph system for Global Online Matrimony.

Patterns combined:
1. Router -> Specialist (intent routing to Match Studio, Safety Audit, or Cultural Advisory)
2. Orchestrator -> Parallel Workers via Send (4 isolated specialists with domain tools)
3. Synthesizer -> Maker-Checker Reflection Loop (quality, cultural sensitivity & safety gate)
"""

import operator
import re
from typing import Annotated, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from src.config import get_model, structured_llm
from src.tools import (
    compute_weighted_score,
    lookup_cultural_norms,
    lookup_visa_and_relocation,
    scan_profile_red_flags,
)

MAX_REVISIONS = 2


# ---------------------------------------------------------------------------
# Structured output schemas (validated via Groq strict json_schema)
# ---------------------------------------------------------------------------
class RouteDecision(BaseModel):
    route: Literal["match_evaluation", "safety_audit", "cultural_advisory"] = Field(
        description=(
            "'match_evaluation' when comparing two candidate profiles or evaluating a full match; "
            "'safety_audit' when auditing a suspicious profile/DM for scam or safety red flags; "
            "'cultural_advisory' for general cross-cultural, family etiquette, or visa/relocation advice."
        )
    )
    reason: str = Field(description="One concise sentence explaining why this route was chosen.")


class SpecialistBrief(BaseModel):
    domain: Literal["values", "culture", "relocation", "trust"]
    focus_instruction: str = Field(
        description="Targeted 1-2 sentence instruction telling this specialist what to inspect."
    )


class MatchPlan(BaseModel):
    briefs: list[SpecialistBrief] = Field(
        description="Exactly four briefs, one for each domain: values, culture, relocation, trust."
    )


class MatchDossierDraft(BaseModel):
    executive_verdict: str = Field(
        description=(
            "Well-structured Markdown synthesis covering: Verdict Summary, Strengths, "
            "Friction Points & Trade-offs, and Relocation/Safety Action Plan."
        )
    )
    discussion_questions: list[str] = Field(
        description="Four specific, respectful questions the couple should align on during their first video call."
    )
    intro_message: str = Field(
        description=(
            "Under 120 words. Culturally respectful first introduction message matching the requested tone. "
            "If Trust Risk is HIGH, write a polite verification/pause note advising live video verification "
            "before proceeding instead of a romantic introduction."
        )
    )


class QualityReview(BaseModel):
    passed: bool = Field(
        description=(
            "True only if: (1) all non-negotiables are respected, (2) any MEDIUM/HIGH trust flags or "
            "visa blockers are clearly surfaced without glossing over them, (3) tone is free of cultural "
            "stereotypes, and (4) intro_message is <= 120 words and safe."
        )
    )
    note: str = Field(description="Specific revision instruction if failed, or 'All quality checks passed.'")


# ---------------------------------------------------------------------------
# Graph State Definitions
# ---------------------------------------------------------------------------
class MatrimonyState(TypedDict):
    mode_hint: str
    route: str
    route_reason: str
    user_query: str
    profile_a: str
    profile_b: str
    intro_tone: str
    additional_context: str
    plan: list[dict]
    specialist_reports: Annotated[list[dict], operator.add]
    overall_score: int
    verdict_band: str
    risk_level: str
    draft_dossier: str
    intro_message: str
    discussion_questions: list[str]
    review_passed: bool
    review_note: str
    revisions: int
    final_output: str
    trace: Annotated[list[str], operator.add]


class SpecialistTaskState(TypedDict):
    domain: str
    focus_instruction: str
    profile_a: str
    profile_b: str
    additional_context: str


# ---------------------------------------------------------------------------
# Specialist Configuration Table (uniformly handled by one worker node)
# ---------------------------------------------------------------------------
SPECIALIST_CONFIGS = {
    "values": {
        "label": "Values & Lifestyle Analyst",
        "tools": [],
        "system_prompt": (
            "You are a Global Matrimony Values & Lifestyle Analyst. Compare Candidate A and Candidate B "
            "on core life pillars: marriage goals, children, career vs. family balance, diet/habits, "
            "finances, and explicitly stated non-negotiables. Be objective and concise (4-6 bullets). "
            "End your response on a new line with exactly: SCORE: <0-100>"
        ),
    },
    "culture": {
        "label": "Cultural & Family Alignment Specialist",
        "tools": [lookup_cultural_norms],
        "system_prompt": (
            "You are a Cross-Cultural & Family Expectations Specialist for global matrimony. "
            "ALWAYS call `lookup_cultural_norms` first for the relevant traditions/regions of both candidates. "
            "Then evaluate parental involvement, festival/faith alignment, language, and potential family "
            "friction points without stereotyping (4-6 bullets). "
            "End your response on a new line with exactly: SCORE: <0-100>"
        ),
    },
    "relocation": {
        "label": "Global Relocation & Visa Advisor",
        "tools": [lookup_visa_and_relocation],
        "system_prompt": (
            "You are a Global Relocation & Spousal Mobility Advisor. "
            "ALWAYS call `lookup_visa_and_relocation` first for the countries/cities of both candidates. "
            "Assess spousal visa timelines, dependent work authorization, dual-career portability, "
            "elderly parent care obligations, and geographic non-negotiables (4-6 bullets). "
            "End your response on a new line with exactly: SCORE: <0-100>"
        ),
    },
    "trust": {
        "label": "Trust & Authenticity Screener",
        "tools": [scan_profile_red_flags],
        "system_prompt": (
            "You are a Matrimony Trust, Consistency & Anti-Scam Screener. "
            "ALWAYS call `scan_profile_red_flags` on the candidate text first. "
            "Check for career/location contradictions, financial requests, video-call avoidance, or "
            "rushed-intimacy pressure. Give 3-5 crisp bullets and state Risk: LOW, MEDIUM, or HIGH. "
            "End your response on a new line with exactly: SCORE: <0-100> (where 90+ = very safe/consistent, "
            "<=40 = high scam/safety risk)."
        ),
    },
}


def _extract_score(text: str, default: int = 70) -> int:
    """Parse trailing 'SCORE: <int>' from specialist output and clamp to 0..100."""
    matches = re.findall(r"SCORE:\s*(\d{1,3})", text, flags=re.IGNORECASE)
    if not matches:
        return default
    return max(0, min(100, int(matches[-1])))


def _extract_tools_used(messages: list) -> list[str]:
    """Collect tool names actually invoked during a specialist agent run."""
    used = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = tc.get("name")
                if name and name not in used:
                    used.append(name)
        elif isinstance(msg, ToolMessage) and getattr(msg, "name", None):
            if msg.name not in used:
                used.append(msg.name)
    return used


def _compute_metrics_from_reports(reports: list[dict]) -> tuple[int, str, str]:
    """Compute overall score, verdict band, and trust risk deterministically from specialist scores."""
    score_map = {r["domain"]: r["score"] for r in reports}
    v = score_map.get("values", 70)
    c = score_map.get("culture", 70)
    r = score_map.get("relocation", 70)
    t = score_map.get("trust", 80)

    overall = round(v * 0.35 + c * 0.25 + r * 0.20 + t * 0.20)
    if t < 50:
        risk_level = "HIGH"
        band = "HOLD / SAFETY REVIEW REQUIRED"
    elif t < 75:
        risk_level = "MEDIUM"
        band = "VERIFY IDENTITY BEFORE PROCEEDING" if overall >= 68 else "CONDITIONAL — VERIFY & ALIGN"
    else:
        risk_level = "LOW"
        if overall >= 82:
            band = "STRONG GLOBAL MATCH"
        elif overall >= 68:
            band = "PROMISING WITH ALIGNMENT TOPICS"
        elif overall >= 50:
            band = "CONDITIONAL — SIGNIFICANT TRADE-OFFS"
        else:
            band = "LOW COMPATIBILITY"
    return overall, band, risk_level


def build_matrimony_graph(api_key: str, reasoning_effort: str = "low"):
    """Compile and return the multi-agent LangGraph workflow for the given Groq API key."""
    fast_model = get_model(api_key=api_key, temperature=0.0, max_tokens=500, reasoning_effort=reasoning_effort)
    assembler_model = get_model(api_key=api_key, temperature=0.2, max_tokens=1300, reasoning_effort=reasoning_effort)

    router_llm = structured_llm(fast_model, RouteDecision)
    planner_llm = structured_llm(fast_model, MatchPlan)
    assembler_llm = structured_llm(assembler_model, MatchDossierDraft)
    reviewer_llm = structured_llm(fast_model, QualityReview)

    specialist_agents = {
        domain: create_agent(
            model=fast_model,
            tools=cfg["tools"],
            system_prompt=cfg["system_prompt"],
        )
        for domain, cfg in SPECIALIST_CONFIGS.items()
    }

    safety_agent = create_agent(
        model=fast_model,
        tools=[scan_profile_red_flags],
        system_prompt=(
            "You are a Global Matrimony Trust & Anti-Scam Specialist. ALWAYS run `scan_profile_red_flags` "
            "on the user's input first. Then deliver: (1) Risk Rating (LOW / MEDIUM / HIGH), "
            "(2) Specific Red Flags or Inconsistencies observed, and (3) a practical 5-step Safe "
            "Verification Checklist (video verification, independent corroboration, zero financial transfers)."
        ),
    )

    advisory_agent = create_agent(
        model=fast_model,
        tools=[lookup_cultural_norms, lookup_visa_and_relocation],
        system_prompt=(
            "You are a Senior Global Matrimony Cross-Cultural & Relocation Concierge. "
            "Use `lookup_cultural_norms` and `lookup_visa_and_relocation` whenever regions, traditions, "
            "or countries are mentioned. Give practical, empathetic, non-stereotyping advice with clear "
            "actionable steps for couples and families."
        ),
    )

    # -----------------------------------------------------------------------
    # Nodes
    # -----------------------------------------------------------------------
    def router_node(state: MatrimonyState):
        mode_hint = state.get("mode_hint", "auto")
        if mode_hint in ("match_evaluation", "safety_audit", "cultural_advisory"):
            return {
                "route": mode_hint,
                "route_reason": f"Explicitly selected {mode_hint} studio workflow.",
                "trace": [f"[Router] Selected workflow: {mode_hint}"],
            }

        summary_parts = []
        if state.get("user_query"):
            summary_parts.append("User Query:\n" + state["user_query"])
        if state.get("profile_a") or state.get("profile_b"):
            summary_parts.append("Candidate A:\n" + state.get("profile_a", "(none)"))
            summary_parts.append("Candidate B:\n" + state.get("profile_b", "(none)"))

        decision = router_llm.invoke([
            SystemMessage(
                content=(
                    "You are the intake router for a Global Online Matrimony AI Concierge. "
                    "Classify the request into 'match_evaluation', 'safety_audit', or 'cultural_advisory'. "
                    "Do not answer the request itself."
                )
            ),
            HumanMessage(content="\n\n".join(summary_parts)),
        ])
        return {
            "route": decision.route,
            "route_reason": decision.reason,
            "trace": [f"[Router] Routed to '{decision.route}' — {decision.reason}"],
        }

    def route_selector(state: MatrimonyState) -> str:
        return state["route"]

    def match_planner(state: MatrimonyState):
        """Orchestrator: inspects both profiles and dispatches tailored briefs for 4 specialists."""
        prompt = (
            "Plan a parallel 4-specialist global matrimony compatibility assessment.\n"
            "Produce exactly 4 briefs covering domains: values, culture, relocation, trust.\n"
            "Tailor each focus_instruction to the specific details and potential friction points "
            "visible in these two profiles.\n\n"
            f"Candidate A:\n{state['profile_a']}\n\n"
            f"Candidate B:\n{state['profile_b']}\n\n"
            f"Additional Context: {state.get('additional_context') or 'None'}"
        )
        plan = planner_llm.invoke([
            SystemMessage(content="You are the Lead Matchmaking Orchestrator. Return 4 targeted specialist briefs."),
            HumanMessage(content=prompt),
        ])
        brief_dicts = [b.model_dump() for b in plan.briefs]
        # Guarantee all 4 domains exist even if the model reordered or missed one
        seen = {b["domain"] for b in brief_dicts}
        for domain in ("values", "culture", "relocation", "trust"):
            if domain not in seen:
                brief_dicts.append({"domain": domain, "focus_instruction": f"Evaluate {domain} alignment thoroughly."})

        return {
            "plan": brief_dicts,
            "trace": ["[Orchestrator] Planned 4 parallel specialist briefs (values, culture, relocation, trust)"],
        }

    def fan_out_specialists(state: MatrimonyState):
        return [
            Send(
                "specialist_worker",
                {
                    "domain": item["domain"],
                    "focus_instruction": item["focus_instruction"],
                    "profile_a": state["profile_a"],
                    "profile_b": state["profile_b"],
                    "additional_context": state.get("additional_context", ""),
                },
            )
            for item in state["plan"]
        ]

    def specialist_worker(task: SpecialistTaskState):
        domain = task["domain"]
        cfg = SPECIALIST_CONFIGS[domain]
        agent = specialist_agents[domain]
        msg = (
            f"Focus Instruction: {task['focus_instruction']}\n\n"
            f"Candidate A:\n{task['profile_a']}\n\n"
            f"Candidate B:\n{task['profile_b']}\n\n"
            f"Additional Context: {task.get('additional_context') or 'None'}"
        )
        result = agent.invoke({"messages": [HumanMessage(content=msg)]})
        raw_text = result["messages"][-1].content.strip()
        score = _extract_score(raw_text)
        tools_used = _extract_tools_used(result["messages"])
        tools_note = f" (tools: {', '.join(tools_used)})" if tools_used else " (no external tool)"

        report = {
            "domain": domain,
            "label": cfg["label"],
            "score": score,
            "tools_used": tools_used,
            "analysis": raw_text,
        }
        return {
            "specialist_reports": [report],
            "trace": [f"[Worker: {cfg['label']}] Score={score}/100{tools_note}"],
        }

    def concierge_assembler(state: MatrimonyState):
        """Synthesizer / Maker: merges specialist findings, computes score, and drafts intro."""
        overall, band, risk_level = _compute_metrics_from_reports(state["specialist_reports"])
        # Also invoke compute_weighted_score deterministically so the official rubric is logged
        score_map = {r["domain"]: r["score"] for r in state["specialist_reports"]}
        rubric_summary = compute_weighted_score.invoke({
            "values_score": score_map.get("values", 70),
            "culture_score": score_map.get("culture", 70),
            "relocation_score": score_map.get("relocation", 70),
            "trust_score": score_map.get("trust", 80),
        })

        reports_block = "\n\n".join(
            f"### {r['label']} (Score: {r['score']}/100)\n{r['analysis']}"
            for r in state["specialist_reports"]
        )

        revisions = state.get("revisions", 0)
        if revisions == 0:
            task_header = (
                "Synthesize the 4 specialist reports into an executive match dossier, 4 first-call "
                "questions, and a personalized intro message."
            )
            previous_block = ""
        else:
            task_header = (
                f"REVISION ROUND {revisions}: The Quality & Cultural Compliance Reviewer rejected the "
                f"previous draft with this critique:\n{state['review_note']}\n"
                "Fix every issue noted while keeping accurate facts from the specialist reports."
            )
            previous_block = (
                f"\n\nPrevious Draft Dossier:\n{state['draft_dossier']}\n\n"
                f"Previous Intro Message:\n{state['intro_message']}"
            )

        prompt = (
            f"{task_header}\n\n"
            f"Official Rubric Result: {rubric_summary}\n"
            f"Trust Risk Level: {risk_level}\n"
            f"Requested Intro Tone: {state.get('intro_tone') or 'Warm & Respectful'}\n\n"
            f"Candidate A:\n{state['profile_a']}\n\n"
            f"Candidate B:\n{state['profile_b']}\n\n"
            f"Specialist Reports:\n{reports_block}"
            f"{previous_block}"
        )

        draft = assembler_llm.invoke([
            SystemMessage(
                content=(
                    "You are the Lead Global Matrimony Concierge. Produce an honest, empathetic, "
                    "culturally respectful dossier. Never gloss over HIGH/MEDIUM trust flags or "
                    "hard relocation constraints."
                )
            ),
            HumanMessage(content=prompt),
        ])

        return {
            "overall_score": overall,
            "verdict_band": band,
            "risk_level": risk_level,
            "draft_dossier": draft.executive_verdict.strip(),
            "discussion_questions": draft.discussion_questions,
            "intro_message": draft.intro_message.strip(),
            "final_output": draft.executive_verdict.strip(),
            "trace": [
                f"[Synthesizer] Assembled version {revisions + 1} | {rubric_summary}"
            ],
        }

    def quality_reviewer(state: MatrimonyState):
        """Checker / Reflection gate: enforces safety, cultural sensitivity, and non-negotiables."""
        reports_summary = "\n".join(
            f"- {r['label']}: score {r['score']}/100 | {r['analysis'][:350]}"
            for r in state["specialist_reports"]
        )
        intro_word_count = len(state["intro_message"].split())
        review = reviewer_llm.invoke([
            SystemMessage(
                content=(
                    "You are the Quality, Cultural Sensitivity & Safety Compliance Reviewer. "
                    "Audit the draft dossier and intro message strictly against the specialist findings "
                    "and both candidates' non-negotiables. Fail if any HIGH/MEDIUM trust risk or hard "
                    "relocation conflict is hidden, if cultural stereotypes appear, or if the intro exceeds 120 words."
                )
            ),
            HumanMessage(
                content=(
                    f"Trust Risk Level: {state['risk_level']}\n"
                    f"Intro Word Count: {intro_word_count}\n\n"
                    f"Candidate A:\n{state['profile_a']}\n\n"
                    f"Candidate B:\n{state['profile_b']}\n\n"
                    f"Specialist Summary:\n{reports_summary}\n\n"
                    f"Draft Dossier:\n{state['draft_dossier']}\n\n"
                    f"Draft Intro Message:\n{state['intro_message']}"
                )
            ),
        ])
        verdict_label = "PASS" if review.passed else "FAIL"
        next_revisions = state.get("revisions", 0) + (0 if review.passed else 1)
        return {
            "review_passed": review.passed,
            "review_note": review.note,
            "revisions": next_revisions,
            "trace": [f"[Maker-Checker Reviewer] {verdict_label} — {review.note}"],
        }

    def after_review(state: MatrimonyState) -> str:
        if state["review_passed"]:
            return "done"
        if state["revisions"] > MAX_REVISIONS:
            return "done"
        return "revise"

    def safety_audit_node(state: MatrimonyState):
        payload = state.get("user_query") or (
            f"Candidate A:\n{state.get('profile_a', '')}\n\nCandidate B:\n{state.get('profile_b', '')}"
        )
        result = safety_agent.invoke({"messages": [HumanMessage(content=payload)]})
        text = result["messages"][-1].content.strip()
        tools_used = _extract_tools_used(result["messages"])
        risk_level = "HIGH" if "HIGH" in text.upper() else ("MEDIUM" if "MEDIUM" in text.upper() else "LOW")
        return {
            "risk_level": risk_level,
            "final_output": text,
            "review_passed": True,
            "review_note": "Direct Safety Specialist Audit completed.",
            "trace": [f"[Safety Audit Specialist] Completed (Risk: {risk_level}, tools: {', '.join(tools_used) or 'none'})"],
        }

    def cultural_advisory_node(state: MatrimonyState):
        payload = state.get("user_query") or state.get("additional_context") or (
            f"Candidate A:\n{state.get('profile_a', '')}\n\nCandidate B:\n{state.get('profile_b', '')}"
        )
        result = advisory_agent.invoke({"messages": [HumanMessage(content=payload)]})
        text = result["messages"][-1].content.strip()
        tools_used = _extract_tools_used(result["messages"])
        return {
            "final_output": text,
            "review_passed": True,
            "review_note": "Direct Cultural & Relocation Advisory completed.",
            "trace": [f"[Cultural & Relocation Advisor] Completed (tools: {', '.join(tools_used) or 'none'})"],
        }

    # -----------------------------------------------------------------------
    # Assemble Graph
    # -----------------------------------------------------------------------
    builder = StateGraph(MatrimonyState)
    builder.add_node("router", router_node)
    builder.add_node("match_planner", match_planner)
    builder.add_node("specialist_worker", specialist_worker)
    builder.add_node("concierge_assembler", concierge_assembler)
    builder.add_node("quality_reviewer", quality_reviewer)
    builder.add_node("safety_audit", safety_audit_node)
    builder.add_node("cultural_advisory", cultural_advisory_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_selector,
        {
            "match_evaluation": "match_planner",
            "safety_audit": "safety_audit",
            "cultural_advisory": "cultural_advisory",
        },
    )
    builder.add_conditional_edges("match_planner", fan_out_specialists, ["specialist_worker"])
    builder.add_edge("specialist_worker", "concierge_assembler")
    builder.add_edge("concierge_assembler", "quality_reviewer")
    builder.add_conditional_edges(
        "quality_reviewer",
        after_review,
        {"revise": "concierge_assembler", "done": END},
    )
    builder.add_edge("safety_audit", END)
    builder.add_edge("cultural_advisory", END)

    return builder.compile()
