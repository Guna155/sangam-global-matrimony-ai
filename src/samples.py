"""Curated global matrimony sample profiles and router test scenarios."""

MATCH_PRESETS = {
    "Bengaluru Tech Lead & London NHS Doctor (Cross-Border)": {
        "profile_a": (
            "Name: Aarav Nair | Age: 31 | Location: Bengaluru, India (Indian Citizen)\n"
            "Profession: Staff Backend Engineer at a global fintech (hybrid/remote friendly)\n"
            "Background: Raised in Kochi & Bengaluru, moderate Hindu family, parents live in Kochi.\n"
            "Lifestyle & Values: Vegetarian at home, non-smoker, enjoys marathon running, wants 1-2 children, "
            "values financial independence and close ties with both sets of parents.\n"
            "Relocation & Non-negotiables: Open to relocating to London or UK within 12 months if career "
            "transfer or dependent work rights work cleanly; non-negotiable on mutual respect for parents "
            "and no smoking."
        ),
        "profile_b": (
            "Name: Dr. Meera Subramanian | Age: 29 | Location: London, UK (British Citizen, Tamil heritage)\n"
            "Profession: NHS Specialty Registrar (Cardiology), bound to UK hospital rotations for 3+ years\n"
            "Background: Born and raised in London, traditional-meets-modern Tamil family, speaks Tamil & English.\n"
            "Lifestyle & Values: Mostly vegetarian, non-smoker, values calm family weekends, wants 2 children, "
            "expects early respectful conversation between both families after 2-3 video calls.\n"
            "Relocation & Non-negotiables: Cannot relocate out of the UK for at least 4 years due to medical "
            "training; seeks a partner comfortable building life in London with regular annual visits to India."
        ),
        "intro_tone": "Family-Inclusive & Respectful",
        "additional_context": "Both families want a clear 18-month roadmap for UK spouse visa, work rights, and annual India visits.",
    },
    "Toronto Product Lead & Tokyo Architect (Inter-Cultural)": {
        "profile_a": (
            "Name: Liam Chen | Age: 33 | Location: Toronto, Canada (Canadian Citizen, Chinese-Canadian)\n"
            "Profession: Senior Product Manager at a B2B SaaS firm (can work from Singapore/North America, limited Japanese)\n"
            "Background: Bilingual English/Mandarin, progressive family, secular.\n"
            "Lifestyle & Values: Active outdoors, loves cooking, egalitarian household expectations, undecided on "
            "children vs. adopting, wants dual-career equality.\n"
            "Relocation & Non-negotiables: Prefers staying in Canada or an English-friendly global hub; "
            "non-negotiable on equal career prioritization."
        ),
        "profile_b": (
            "Name: Haruka Sato | Age: 30 | Location: Tokyo, Japan (Japanese Citizen)\n"
            "Profession: Commercial Architect at an international studio in Tokyo (fluent Japanese, conversational English)\n"
            "Background: Close-knit family in Yokohama; only daughter, expects to care for aging parents long-term.\n"
            "Lifestyle & Values: Detail-oriented, calm home life, wants 1 child, values respectful communication "
            "and long-term geographic stability.\n"
            "Relocation & Non-negotiables: Reluctant to leave Japan permanently because of architectural licensing "
            "and parent care responsibilities."
        ),
        "intro_tone": "Warm & Direct Modern",
        "additional_context": "Evaluate career portability, language bridge, children expectations, and Tokyo vs. Toronto friction.",
    },
    "High-Risk Suspicious Cross-Border Match (Safety Test)": {
        "profile_a": (
            "Name: Priya Sharma | Age: 30 | Location: Mumbai, India\n"
            "Profession: Chartered Accountant | Values: Honest family life, transparent background check, "
            "wants video calls and family introduction before meeting."
        ),
        "profile_b": (
            "Name: 'Alexander Vance' | Age: 36 | Claimed Location: Oil Rig / Offshore Contractor near Aberdeen, UK\n"
            "Bio & Messages: Claims to be a widowed billionaire consultant working classified offshore contracts. "
            "Says 'my camera broken and cannot video call due to classified work', calls Priya 'my soulmate' "
            "after 2 days, urges 'delete profile and move to telegram only', and hinted at needing temporary "
            "customs fee / USDT crypto transfer for a stranded shipment before visiting Mumbai for urgent marriage."
        ),
        "intro_tone": "Warm & Direct Modern",
        "additional_context": "Priya wants to know if this match is legitimate and how to proceed safely.",
    },
}

CONCIERGE_ROUTER_EXAMPLES = [
    "Audit this matrimony DM for scam risk: 'I am an offshore marine engineer on a secret job, my camera broken so no video calls, let us move to telegram only and please help with a small customs fee via USDT so I can fly to meet you.'",
    "We are an inter-cultural couple (Indian Hindu groom in Singapore, German Catholic bride in Munich). How should we navigate family expectations and EU vs. Singapore relocation timelines?",
    "Evaluate match between a 31yo software engineer in Bengaluru open to moving to London and a 29yo NHS doctor in London who cannot leave the UK for 4 years.",
]
