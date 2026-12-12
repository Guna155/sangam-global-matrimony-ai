# SangamGlobal AI — Global Online Matrimony Multi-Agent Concierge

A Streamlit + LangGraph multi-agent application powered by **Groq (`openai/gpt-oss-120b`)** for cross-border online matrimony evaluation, anti-scam trust screening, relocation feasibility analysis, and culturally respectful introductions.

## Why Multi-Agent? (Domain Problem & Benefits)

Evaluating a cross-border marriage match involves competing dimensions that a single LLM prompt handles poorly:
- **Router -> Specialist Intake**: Routes free-form requests directly to either the full Match Studio, a dedicated Anti-Scam Safety Specialist, or a Cultural & Relocation Advisor—saving latency and tokens.
- **Orchestrator + 4 Parallel Workers (`Send`)**: Runs **Values & Lifestyle**, **Cultural & Family Norms**, **Global Relocation & Spousal Visa**, and **Trust & Red-Flag Screening** specialists simultaneously in isolated contexts.
- **Tool Specialization**: Grounds specialists in deterministic tools (`lookup_cultural_norms`, `lookup_visa_and_relocation`, `scan_profile_red_flags`, `compute_weighted_score`).
- **Maker-Checker Reflection Loop**: A Quality, Cultural Sensitivity & Safety Reviewer audits every assembled dossier and intro message (up to 2 revision cycles) so red flags and non-negotiables are never glossed over.

## Local Setup

```bash
pip install -r requirements.txt
```

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set your `GROQ_API_KEY`:

```toml
GROQ_API_KEY = "gsk_..."
```

Run locally:

```bash
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this directory as a GitHub repository (**never** commit `.streamlit/secrets.toml` or `.env`; `.gitignore` excludes both).
2. Open [https://share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Advanced settings -> Secrets** and paste:
   ```toml
   GROQ_API_KEY = "your_actual_groq_api_key"
   ```
5. Click **Deploy**.
