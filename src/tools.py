"""Domain-specific deterministic tools for Global Matrimony specialist agents."""

from langchain_core.tools import tool

CULTURAL_NORMS_DB = {
    "south asian": (
        "South Asian (Indian / Pakistani / Sri Lankan / Diaspora): Family involvement is typically "
        "medium-to-high; parents often participate early before or right after initial chemistry calls. "
        "Key alignment topics: dietary norms (veg/non-veg/halal/jain), festival observances, expectations "
        "around supporting aging parents, and wedding/relocation timeline."
    ),
    "east asian": (
        "East Asian (Japanese / Korean / Chinese / Diaspora): Harmony, educational/career stability, "
        "and respectful parental introduction are valued. Key alignment topics: language at home, "
        "city vs. suburban family proximity, household financial pooling, and holiday travel expectations."
    ),
    "mena": (
        "Middle East & North Africa (MENA): Strong emphasis on family honor, hospitality, faith alignment, "
        "and clear mutual expectations around mahr/financial security and family roles. Respectful early "
        "clarity with families accelerates trust."
    ),
    "european": (
        "European: High emphasis on individual autonomy, egalitarian partnership, dual-career balance, "
        "and co-decision making. Parents are usually informed once the couple feels serious alignment. "
        "Key topics: work-life balance, language fluency, and EU/Schengen vs. non-EU mobility."
    ),
    "north american": (
        "North American (US / Canada): Individual choice leads, with family blessing welcomed later. "
        "High expectation of transparent communication on finances, parenting philosophy, career mobility, "
        "and egalitarian division of household responsibilities."
    ),
    "latin american": (
        "Latin American: Warmth, close extended-family bonds, expressive communication, and celebratory "
        "family gatherings are central. Key topics: frequent travel back home, bilingual households, "
        "and integrating extended family into major milestones."
    ),
    "intercultural": (
        "Inter-Cultural / Inter-Faith Guidance: Explicitly align early on (1) children's cultural and "
        "spiritual upbringing, (2) dietary/home practices, (3) which countries/festivals anchor the year, "
        "and (4) how each partner will advocate for the other with extended family."
    ),
}

VISA_RELOCATION_DB = {
    "usa": (
        "USA: Spousal immigrant visa (CR-1/IR-1) typically takes 12-18 months; Fiancé(e) (K-1) takes "
        "9-14 months plus Adjustment of Status work-permit wait (~4-8 months). H-1B holders' spouses on "
        "H-4 need an approved I-140 for H-4 EAD work authorization."
    ),
    "uk": (
        "UK: Spouse/Partner Family Visa generally processes in 8-12 weeks (priority options available) "
        "and grants full right to work immediately upon arrival, subject to the UK minimum income "
        "requirement and IHS healthcare surcharge."
    ),
    "canada": (
        "Canada: Spousal sponsorship (Outland/Inland) averages 10-14 months; Inland applicants may qualify "
        "for an Open Work Permit while awaiting permanent residency. Bilingual/professional licensing "
        "recognition should be checked for regulated fields (medicine, law, engineering)."
    ),
    "eu": (
        "EU / Germany / Schengen: Family reunification visas typically take 3-6 months; Germany's "
        "spousal visa grants immediate work authorization, though A1 German language proof is often "
        "required unless exempt (e.g., EU Blue Card spouses)."
    ),
    "uae": (
        "UAE (Dubai / Abu Dhabi): Residence sponsorship by an employed spouse is fast (2-4 weeks) with "
        "no personal income tax, though the dependent spouse needs separate employer sponsorship or a "
        "freelance/self-sponsored permit to work legally."
    ),
    "india": (
        "India: Foreign spouses of Indian citizens/OCI holders can enter on an Entry (X-1) visa and "
        "become eligible to apply for an OCI card after 2 years of registered marriage, granting lifelong "
        "residency and private-sector work rights."
    ),
    "singapore": (
        "Singapore: Dependant's Pass (for EP holders) processes in ~3-6 weeks, but working requires a "
        "separate Employment Pass/S Pass/Work Permit (LOC is restricted). LTVP+ with PLOC can enable "
        "work for spouses of Singapore Citizens/PRs."
    ),
    "australia": (
        "Australia: Partner visas (subclass 309/100 or 820/801) take ~12-24 months for temporary grant, "
        "with full work and Medicare access once granted; bridging visas apply for onshore applicants."
    ),
}

RED_FLAG_PATTERNS = [
    ("financial_solicitation", "Financial request / emergency funds / crypto / investment pitch", [
        "wire", "western union", "crypto", "bitcoin", "usdt", "gift card", "emergency funds",
        "hospital bill", "customs fee", "loan", "invest", "trading platform", "send money",
    ]),
    ("identity_evasion", "Avoidance of live video / in-person verification", [
        "camera broken", "no video", "cannot video", "refuses video", "secret job", "oil rig",
        "deployed", "peacekeeping", "classified", "no social media", "widowed abroad",
    ]),
    ("rushed_intimacy", "Accelerated commitment / love-bombing before basic verification", [
        "soulmate", "marry this month", "secret marriage", "destiny", "never met anyone like you",
        "urgent marriage", "skip meeting family", "move immediately",
    ]),
    ("off_platform_pressure", "Immediate pressure to move to encrypted or unmonitored channels", [
        "whatsapp immediately", "telegram only", "delete profile", "get off this app",
        "private account",
    ]),
]


@tool
def lookup_cultural_norms(region_or_tradition: str) -> str:
    """Look up cross-cultural matrimony norms, family expectations, and alignment topics.

    Accepts regions or traditions such as: south asian, india, east asian, japan, korea,
    china, mena, middle east, european, uk, north american, usa, canada, latin american,
    or intercultural / interfaith.
    """
    query = region_or_tradition.lower()
    alias_map = {
        "south asian": ("south asian", "india", "pakistan", "sri lanka", "bengal", "tamil", "punjab", "hindu", "muslim", "sikh", "jain"),
        "east asian": ("east asian", "japan", "tokyo", "korea", "seoul", "china", "taiwan", "singapore"),
        "mena": ("mena", "middle east", "dubai", "uae", "arab", "saudi", "qatar", "egypt"),
        "european": ("europe", "uk", "london", "germany", "france", "schengen", "eu"),
        "north american": ("north america", "usa", "us", "american", "canada", "toronto", "new york", "california"),
        "latin american": ("latin", "brazil", "mexico", "colombia", "argentina"),
        "intercultural": ("intercultural", "inter-cultural", "interfaith", "inter-faith", "mixed"),
    }
    matches = []
    for key, keywords in alias_map.items():
        if any(word in query for word in keywords):
            matches.append(CULTURAL_NORMS_DB[key])
    if not matches:
        matches.append(CULTURAL_NORMS_DB["intercultural"])
    return "\n\n".join(matches)


@tool
def lookup_visa_and_relocation(country_pair: str) -> str:
    """Look up spousal/partner visa timelines, dependent work rights, and relocation friction.

    Pass the two countries/cities involved, e.g., 'India and UK' or 'Canada and Japan'.
    """
    query = country_pair.lower()
    alias_map = {
        "usa": ("usa", "us", "united states", "america", "new york", "san francisco", "seattle", "austin"),
        "uk": ("uk", "united kingdom", "london", "britain", "manchester", "england"),
        "canada": ("canada", "toronto", "vancouver", "montreal", "ottawa"),
        "eu": ("eu", "europe", "germany", "berlin", "munich", "france", "paris", "netherlands", "amsterdam", "ireland"),
        "uae": ("uae", "dubai", "abu dhabi", "emirates"),
        "india": ("india", "bengaluru", "bangalore", "mumbai", "delhi", "chennai", "hyderabad", "pune"),
        "singapore": ("singapore",),
        "australia": ("australia", "sydney", "melbourne", "brisbane"),
    }
    matches = []
    for key, keywords in alias_map.items():
        if any(word in query for word in keywords):
            matches.append(VISA_RELOCATION_DB[key])
    if not matches:
        return (
            "No exact country match found in quick-reference table. Standard global checklist: "
            "verify (1) spousal visa processing window (typically 3-18 months), (2) dependent work "
            "authorization, (3) professional credential recognition, and (4) tax residency implications."
        )
    return "\n\n".join(matches)


@tool
def scan_profile_red_flags(profile_text: str) -> str:
    """Scan a matrimony profile or message for scam, inconsistency, and safety red flags."""
    lowered = profile_text.lower()
    findings = []
    for code, label, keywords in RED_FLAG_PATTERNS:
        hits = [kw for kw in keywords if kw in lowered]
        if hits:
            findings.append(f"- [{code.upper()}] {label} (matched indicators: {', '.join(hits)})")

    if not findings:
        return (
            "Automated Pattern Scan: No explicit scam keywords detected. "
            "Risk Baseline: LOW (still recommend standard live video verification and family/workplace "
            "sanity check before meeting or sharing sensitive documents)."
        )

    severity = "HIGH" if len(findings) >= 2 or any("FINANCIAL" in f or "IDENTITY" in f for f in findings) else "MEDIUM"
    return (
        f"Automated Pattern Scan — Preliminary Risk: {severity}\n"
        + "\n".join(findings)
        + "\nRequired Safeguards: Do not send money, insist on live video verification, and verify "
          "independent public/family context before any travel or financial commitment."
    )


@tool
def compute_weighted_score(
    values_score: int,
    culture_score: int,
    relocation_score: int,
    trust_score: int,
) -> str:
    """Compute the official weighted global matrimony compatibility index (0-100).

    Weights: Values & Lifestyle 35%, Cultural & Family 25%, Relocation & Logistics 20%, Trust 20%.
    """
    clamped = [max(0, min(100, s)) for s in (values_score, culture_score, relocation_score, trust_score)]
    v, c, r, t = clamped
    overall = round(v * 0.35 + c * 0.25 + r * 0.20 + t * 0.20)
    if t < 50:
        band = "HOLD / SAFETY REVIEW REQUIRED (Trust score below threshold)"
    elif overall >= 82:
        band = "STRONG GLOBAL MATCH"
    elif overall >= 68:
        band = "PROMISING WITH ALIGNMENT TOPICS"
    elif overall >= 50:
        band = "CONDITIONAL — SIGNIFICANT TRADE-OFFS"
    else:
        band = "LOW COMPATIBILITY"
    return f"Weighted Score: {overall}/100 | Verdict Band: {band} (V={v}, C={c}, R={r}, T={t})"
