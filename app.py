"""Streamlit app for SangamGlobal AI — Global Online Matrimony Multi-Agent Concierge."""

import time

import streamlit as st

from src.config import GROQ_MODEL, get_groq_api_key
from src.graph import build_matrimony_graph
from src.samples import CONCIERGE_ROUTER_EXAMPLES, MATCH_PRESETS

st.set_page_config(
    page_title="SangamGlobal AI — Global Matrimony Concierge",
    page_icon="💍",
    layout="wide",
)

# Subtle custom styling for cards and metrics
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #6B1D3A 0%, #B83B5E 55%, #D97757 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #FFFDF9;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.9rem; color: #FFFDF9; }
    .hero-banner p { margin: 0.4rem 0 0 0; opacity: 0.94; font-size: 0.98rem; }
    .badge-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: rgba(255,255,255,0.18);
        margin-right: 0.4rem;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    """Populate default preset values in session_state once."""
    default_name = next(iter(MATCH_PRESETS))
    default_data = MATCH_PRESETS[default_name]
    defaults = {
        "preset_name": default_name,
        "profile_a": default_data["profile_a"],
        "profile_b": default_data["profile_b"],
        "intro_tone": default_data["intro_tone"],
        "additional_context": default_data["additional_context"],
        "router_query": CONCIERGE_ROUTER_EXAMPLES[0],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset() -> None:
    """Update form fields when the user picks a new match preset."""
    chosen = MATCH_PRESETS[st.session_state["preset_name"]]
    st.session_state["profile_a"] = chosen["profile_a"]
    st.session_state["profile_b"] = chosen["profile_b"]
    st.session_state["intro_tone"] = chosen["intro_tone"]
    st.session_state["additional_context"] = chosen["additional_context"]


def initial_graph_state(**overrides) -> dict:
    """Build a complete initial MatrimonyState dictionary."""
    base = {
        "mode_hint": "auto",
        "route": "",
        "route_reason": "",
        "user_query": "",
        "profile_a": "",
        "profile_b": "",
        "intro_tone": "Warm & Direct Modern",
        "additional_context": "",
        "plan": [],
        "specialist_reports": [],
        "overall_score": 0,
        "verdict_band": "",
        "risk_level": "LOW",
        "draft_dossier": "",
        "intro_message": "",
        "discussion_questions": [],
        "review_passed": False,
        "review_note": "",
        "revisions": 0,
        "final_output": "",
        "trace": [],
    }
    base.update(overrides)
    return base


init_session_state()

# ---------------------------------------------------------------------------
# Sidebar: Model, Secrets Status, Presets
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Engine Configuration")
    override_key = st.text_input(
        "Groq API Key Override (optional)",
        type="password",
        placeholder="Uses .streamlit/secrets.toml or .env",
    )
    api_key, key_source = get_groq_api_key(override_key)

    st.caption(f"**Provider:** Groq Cloud")
    st.caption(f"**Model:** `{GROQ_MODEL}`")
    if api_key:
        st.success(f"API Key loaded from: {key_source}")
    else:
        st.error("GROQ_API_KEY not found. Add it to `.streamlit/secrets.toml` or paste it above.")

    reasoning_effort = st.selectbox(
        "Reasoning Effort",
        options=["low", "medium"],
        index=0,
        help="Low is faster and ideal for Groq free-tier throughput; medium spends more reasoning tokens.",
    )

    st.divider()
    st.subheader("Sample Global Scenarios")
    st.selectbox(
        "Load a preset into Match Studio",
        options=list(MATCH_PRESETS.keys()),
        key="preset_name",
        on_change=apply_preset,
    )

    st.divider()
    st.markdown(
        "**Multi-Agent Patterns Active**\n"
        "- **Router -> Specialist** intake classification\n"
        "- **Orchestrator -> 4 Parallel Workers** (`Send`)\n"
        "- **Tool-Grounded Specialists** (Norms, Visas, Red Flags)\n"
        "- **Maker-Checker Reflection Loop** (up to 2 revisions)"
    )

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>💍 SangamGlobal AI — Cross-Border Matrimony Concierge</h1>
        <p>Multi-agent global matchmaking, relocation feasibility, anti-scam screening & culturally aware introductions.</p>
        <span class="badge-pill">Groq · {GROQ_MODEL}</span>
        <span class="badge-pill">LangGraph Parallel Send</span>
        <span class="badge-pill">Maker-Checker Quality Gate</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_studio, tab_router, tab_arch = st.tabs([
    "1. Match Compatibility & Intro Studio",
    "2. Smart Concierge Router",
    "3. Architecture & Multi-Agent Benefits",
])


def render_trace_box(trace: list[str], elapsed_s: float) -> None:
    """Render chronological agent execution trace."""
    with st.expander(f"Live Multi-Agent Execution Trace ({len(trace)} steps · {elapsed_s:.1f}s)", expanded=True):
        for idx, step in enumerate(trace, start=1):
            st.markdown(f"`{idx:02d}` {step}")


# ---------------------------------------------------------------------------
# Tab 1: Full Match Evaluation (Orchestrator + 4 Parallel Workers + Maker-Checker)
# ---------------------------------------------------------------------------
with tab_studio:
    st.markdown(
        "Compare two global profiles across **Values**, **Cultural & Family Alignment**, "
        "**Visa & Relocation Feasibility**, and **Trust/Safety** in parallel, followed by a "
        "Maker-Checker review loop."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        profile_a = st.text_area("Candidate A Profile", key="profile_a", height=220)
    with col_b:
        profile_b = st.text_area("Candidate B Profile", key="profile_b", height=220)

    col_tone, col_ctx = st.columns([1, 2])
    with col_tone:
        intro_tone = st.selectbox(
            "Introduction Message Tone",
            options=["Family-Inclusive & Respectful", "Warm & Direct Modern", "Brief & Formal"],
            key="intro_tone",
        )
    with col_ctx:
        additional_context = st.text_input(
            "Additional Priorities / Family Context",
            key="additional_context",
        )

    run_match = st.button("Run Multi-Agent Match Evaluation", type="primary", use_container_width=True)

    if run_match:
        if not api_key:
            st.error("Please configure GROQ_API_KEY in `.streamlit/secrets.toml` or the sidebar first.")
        elif not profile_a.strip() or not profile_b.strip():
            st.warning("Please enter both Candidate A and Candidate B profiles.")
        else:
            start_t = time.perf_counter()
            with st.spinner("Orchestrating 4 specialist agents in parallel & running Maker-Checker review..."):
                graph = build_matrimony_graph(api_key=api_key, reasoning_effort=reasoning_effort)
                result = graph.invoke(
                    initial_graph_state(
                        mode_hint="match_evaluation",
                        profile_a=profile_a,
                        profile_b=profile_b,
                        intro_tone=intro_tone,
                        additional_context=additional_context,
                    )
                )
            elapsed = time.perf_counter() - start_t

            # Top KPI strip
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Weighted Match Score", f"{result['overall_score']}/100")
            k2.metric("Trust Risk Level", result["risk_level"])
            k3.metric("Maker-Checker Gate", "PASSED" if result["review_passed"] else "FLAGGED")
            k4.metric("Revision Loops", str(result["revisions"]))

            if result["risk_level"] == "HIGH":
                st.error(f"**Verdict Band:** {result['verdict_band']} — High safety/scam risk detected!")
            elif result["risk_level"] == "MEDIUM":
                st.warning(f"**Verdict Band:** {result['verdict_band']}")
            else:
                st.success(f"**Verdict Band:** {result['verdict_band']}")

            # Parallel Specialist Breakdown
            st.subheader("Parallel Specialist Assessments")
            reports = result.get("specialist_reports", [])
            if reports:
                spec_tabs = st.tabs([f"{r['label']} ({r['score']}/100)" for r in reports])
                for spec_tab, rep in zip(spec_tabs, reports):
                    with spec_tab:
                        tools_label = ", ".join(rep["tools_used"]) if rep["tools_used"] else "Direct reasoning (no external tool)"
                        st.caption(f"**Tools invoked:** `{tools_label}`")
                        st.markdown(rep["analysis"])

            # Synthesized Executive Dossier & First Introduction
            out_col, side_col = st.columns([3, 2])
            with out_col:
                st.subheader("Executive Match Dossier")
                st.markdown(result["draft_dossier"])

            with side_col:
                st.subheader("First-Call Discovery Questions")
                for idx, q in enumerate(result.get("discussion_questions", []), start=1):
                    st.markdown(f"**{idx}.** {q}")

                st.subheader("Drafted Introduction Message")
                st.info(result["intro_message"])
                st.caption(
                    f"Maker-Checker Note: {result['review_note']} "
                    f"({len(result['intro_message'].split())} words)"
                )

            render_trace_box(result["trace"], elapsed)


# ---------------------------------------------------------------------------
# Tab 2: Smart Concierge Router (Dynamic Routing across all 3 workflows)
# ---------------------------------------------------------------------------
with tab_router:
    st.markdown(
        "Submit any global matrimony request. The **Router Agent** classifies the intent "
        "(`match_evaluation`, `safety_audit`, or `cultural_advisory`) using strict JSON schema "
        "and dispatches to the right specialist or multi-agent pipeline."
    )

    ex_cols = st.columns(3)
    for idx, (col, example_text) in enumerate(zip(ex_cols, CONCIERGE_ROUTER_EXAMPLES), start=1):
        with col:
            if st.button(f"Load Example {idx}", key=f"ex_btn_{idx}", use_container_width=True):
                st.session_state["router_query"] = example_text

    router_query = st.text_area("Your Request", key="router_query", height=130)
    run_router = st.button("Route & Execute Request", type="primary", use_container_width=True)

    if run_router:
        if not api_key:
            st.error("Please configure GROQ_API_KEY in `.streamlit/secrets.toml` or the sidebar first.")
        elif not router_query.strip():
            st.warning("Please enter a request.")
        else:
            start_t = time.perf_counter()
            with st.spinner("Router classifying request and dispatching to specialists..."):
                graph = build_matrimony_graph(api_key=api_key, reasoning_effort=reasoning_effort)
                # When router picks match_evaluation from free-text, pass query as both profiles/context safely
                result = graph.invoke(
                    initial_graph_state(
                        mode_hint="auto",
                        user_query=router_query,
                        profile_a=router_query,
                        profile_b="Evaluate the counterpart/scenario described in the request above.",
                    )
                )
            elapsed = time.perf_counter() - start_t

            st.info(f"**Router Decision:** `{result['route']}` — {result['route_reason']}")
            st.subheader("Specialist Response")
            st.markdown(result["final_output"])
            if result.get("intro_message"):
                st.subheader("Suggested Introduction / Action Note")
                st.success(result["intro_message"])
            render_trace_box(result["trace"], elapsed)


# ---------------------------------------------------------------------------
# Tab 3: Architecture & Benefits Explanation
# ---------------------------------------------------------------------------
with tab_arch:
    st.subheader("Why Global Online Matrimony Needs a Multi-Agent Architecture")
    st.markdown(
        """
        Cross-border matrimony is a high-stakes, multi-disciplinary decision problem where a **single monolithic LLM prompt fails**:
        it blurs immigration law with cultural etiquette, overlooks subtle romance-scam indicators when trying to sound encouraging,
        and either stereotypes cultures or ignores hard geographic non-negotiables.

        ### Multi-Agent Patterns & Concrete Engineering Benefits

        | Pattern | Where Used | Concrete Benefit |
        |---|---|---|
        | **Router -> Specialist** | `router` -> `match_evaluation` / `safety_audit` / `cultural_advisory` | **Speed & Cost Efficiency**: Scam DM audits and cultural questions go straight to focused tool-using specialists without invoking the heavy 4-worker evaluation pipeline. |
        | **Orchestrator -> Parallel Workers (`Send`)** | `match_planner` -> 4 concurrent `specialist_worker` nodes | **4x Lower Latency + Context Isolation**: Values, Cultural Norms, Visa/Relocation, and Trust/Scam agents execute simultaneously in isolated context windows. |
        | **Tool Specialization** | `lookup_cultural_norms`, `lookup_visa_and_relocation`, `scan_profile_red_flags`, `compute_weighted_score` | **Grounded Accuracy**: Deterministic immigration timelines, cultural guidance, red-flag heuristics, and weighted scoring prevent hallucinated numbers or visas. |
        | **Maker-Checker Reflection Loop** | `concierge_assembler` <-> `quality_reviewer` (max 2 revisions) | **Quality & Safety Guarantee**: Explicitly rejects drafts that hide `MEDIUM`/`HIGH` trust risks, violate non-negotiables, stereotype, or exceed the 120-word intro cap. |
        """
    )

    st.subheader("Compiled LangGraph Topology (Mermaid)")
    mermaid_source = """flowchart TD
    START([START]) --> router[Router: Strict JSON Schema]
    router -->|match_evaluation| match_planner[Orchestrator: Match Planner]
    router -->|safety_audit| safety_audit[Safety & Anti-Scam Specialist]
    router -->|cultural_advisory| cultural_advisory[Cultural & Relocation Advisor]
    match_planner -->|Send x4 Parallel| values[Values Analyst]
    match_planner -->|Send x4 Parallel| culture[Cultural Specialist + Tool]
    match_planner -->|Send x4 Parallel| relocation[Relocation Advisor + Tool]
    match_planner -->|Send x4 Parallel| trust[Trust Screener + Tool]
    values --> concierge_assembler[Synthesizer / Maker]
    culture --> concierge_assembler
    relocation --> concierge_assembler
    trust --> concierge_assembler
    concierge_assembler --> quality_reviewer[Maker-Checker Quality Gate]
    quality_reviewer -->|FAIL: revise| concierge_assembler
    quality_reviewer -->|PASS or max revisions| END([END])
    safety_audit --> END
    cultural_advisory --> END"""
    st.code(mermaid_source, language="mermaid")
