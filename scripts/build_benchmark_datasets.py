"""Build the public `customers` and `tickets` benchmark datasets and naive baseline programs.

100% synthetic, realistic European & global B2B scenarios with zero customer PII.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decision_trainer.schema import DatasetExample, DecisionProgram, QuestionSpec, save_dataset


def build_customers() -> tuple[DecisionProgram, list[DatasetExample]]:
    naive = DecisionProgram(
        name="customer_qualification",
        model="cloudflare/clef-flash",
        description="Classify inbound B2B AI cloud signups into qualification tiers and flag urgent sales follow-ups.",
        targets=[
            QuestionSpec(
                name="tier",
                type="choice",
                instructions="How should we classify this new B2B signup?",
                criteria={
                    "qualify": "Good potential customer to book a call with",
                    "nurture": "Possible future customer, keep in self-serve",
                    "disqualify": "Not a customer for our product",
                },
            ),
            QuestionSpec(
                name="fast_track",
                type="noul",
                instructions="Should an engineer reach out today to book a technical call?",
            ),
        ],
    )

    # Archetypes designed around real multi-signal B2B classification failure modes
    archetypes = [
        # 1. Stealth / modest-title technical decision-maker with live prod migration (qualify + fast_track=True)
        (
            "qualify",
            True,
            "technical_ic_buyer_urgent",
            "In-house senior engineer moving live production inference workload with an active cost or residency trigger.",
            [
                {"role": "Member of Technical Staff", "company_bio": "Vertical AI co-pilot for European patent attorneys (42 employees, Series A).", "hq": "Munich, DE", "email_type": "work", "note": "Moving 180M daily tokens off closed US endpoints before Q1 client audit. Testing latency this week."},
                {"role": "Staff Platform Engineer", "company_bio": "B2B customer service automation platform serving 300+ retail brands (110 staff).", "hq": "Amsterdam, NL", "email_type": "work", "note": "Inference spend hit $19k/mo on frontier APIs. Benchmarking open models for ticket routing right now."},
                {"role": "Principal ML Engineer", "company_bio": " RegTech compliance and KYC document verification SaaS (85 employees).", "hq": "Zurich, CH", "email_type": "work", "note": "Swiss banking clients require zero data retention in Europe. Need dedicated or high-throughput serverless by next sprint."},
                {"role": "Tech Lead, AI Infrastructure", "company_bio": " Cloud accounting software for SMEs founded 2016 (420 employees).", "hq": "Berlin, DE", "email_type": "work", "note": "Wir rollen nächsten Monat unseren KI-Belegprüfer für 40.000 Kunden aus und brauchen EU-Hosting ohne Prompt-Speicherung."},
                {"role": "Abteilungsleiter Digitale Plattformen", "company_bio": "Industrial logistics and fleet management software provider (650 employees).", "hq": "Hamburg, DE", "email_type": "work", "note": "Ablösung unserer bisherigen Azure-Testumgebung für Echtzeit-Dispositionsmodelle. Suche technisches Gespräch diese Woche."},
                {"role": "Head of Engineering", "company_bio": "Healthcare clinical coding and voice transcription platform (55 employees).", "hq": "Paris, FR", "email_type": "work", "note": "Nous devons basculer notre pipeline de classification médicale vers des serveurs européens sous 15 jours."},
                {"role": "Co-Founder & CTO", "company_bio": "Stealth developer security startup (8 engineers, ex-Google/ETH, $6M seed closed).", "hq": "Zurich, CH", "email_type": "work", "note": "Running automated code-review agents across large repos. Looking for fast open coding models with high prefix cache hit rates."},
                {"role": "VP Engineering", "company_bio": "European B2B procurement marketplace (290 employees).", "hq": "Stockholm, SE", "email_type": "work", "note": "Evaluating LiteLLM gateway providers for 140 internal engineers + production catalog matching. Can we test burst capacity?"},
            ],
        ),
        # 2. Qualified technical buyer, steady exploration without immediate fire (qualify + fast_track=False)
        (
            "qualify",
            False,
            "qualified_steady",
            "Decision-maker at an ICP company with real AI workloads, exploring without an immediate deadline.",
            [
                {"role": "CTO", "company_bio": "B2B HR analytics and workforce planning SaaS (75 employees).", "hq": "Vienna, AT", "email_type": "work", "note": "Exploring European open-model providers for our H1 product roadmap."},
                {"role": "Director of AI", "company_bio": "Supply-chain visibility software for European manufacturers (190 employees).", "hq": "Lyon, FR", "email_type": "work", "note": "Comparing open-weight models against our current Bedrock setup."},
                {"role": "Head of Machine Learning", "company_bio": "Property management software company adding document workflows (130 employees).", "hq": "Frankfurt, DE", "email_type": "work", "note": "Signed up to run a few internal evals on German contract extraction."},
                {"role": "Founder", "company_bio": "B2B sales intelligence SaaS (24 employees, $3M ARR).", "hq": "London, UK", "email_type": "work", "note": "Testing classification and embedding endpoints for our next release."},
                {"role": "Engineering Manager, Core AI", "company_bio": "Fintech expense management platform (210 employees).", "hq": "Dublin, IE", "email_type": "work", "note": "Checking API compatibility with our internal evaluation harness."},
                {"role": "Lead AI Architect", "company_bio": "Insurance claims software vendor (340 employees).", "hq": "Cologne, DE", "email_type": "work", "note": "Evaluieren offene Sprachmodelle für zukünftige Schaden-Triage."},
            ],
        ),
        # 3. Trap: VC / Investor with "Platform" or "AI" title (disqualify + fast_track=False)
        (
            "disqualify",
            False,
            "trap_investor_platform_title",
            "Venture capital or private equity investor whose title includes 'Platform' or 'AI', not an inference buyer.",
            [
                {"role": "Head of Platform & AI", "company_bio": "Early-stage European B2B venture capital fund ($450M AUM) backing AI-native founders.", "hq": "Berlin, DE", "email_type": "work", "note": "Mapping the European AI infrastructure landscape and benchmarking providers for our portfolio companies. Let's jump on a call ASAP!"},
                {"role": "VP, Technical Platform", "company_bio": "Global growth equity firm investing in enterprise software and cloud infrastructure.", "hq": "London, UK", "email_type": "work", "note": "Putting together our quarterly market thesis on sovereign European inference. Would love 30 mins with your founders this week."},
                {"role": "Principal, AI & DeepTech", "company_bio": "Seed and Series A venture fund focused on DACH industrial tech.", "hq": "Munich, DE", "email_type": "work", "note": "Tracking open-model adoption metrics across Europe. Urgent request to connect before our Monday partner meeting."},
                {"role": "Partner, Portfolio Operations", "company_bio": "Venture studio and seed fund.", "hq": "Paris, FR", "email_type": "work", "note": "Looking at perk partnerships and credit packages for our batch startups."},
            ],
        ),
        # 4. Trap: Competing GPU cloud / inference provider / hardware broker (disqualify + fast_track=False)
        (
            "disqualify",
            False,
            "trap_competitor_or_broker",
            "Inference API competitor or GPU hardware broker/supplier, not an inference customer.",
            [
                {"role": "Senior Inference Engineer", "company_bio": "Serverless open-model API and multi-cloud GPU inference platform.", "hq": "San Francisco, US", "email_type": "work", "note": "Testing throughput and time-to-first-token across European endpoints."},
                {"role": "Head of Strategic Partnerships", "company_bio": "Colocation data centre operator and bare-metal H200/B200 wholesale lessor.", "hq": "Frankfurt, DE", "email_type": "work", "note": "We have 16MW coming online in Q2 and want to offer GPU capacity to your team urgently. Let's book a call today!"},
                {"role": "Solutions Architect", "company_bio": " Sovereign cloud selling managed LLM endpoints and GPU clusters under its own brand.", "hq": "Helsinki, FI", "email_type": "work", "note": "Checking your System One schema format and model catalogue."},
                {"role": "Managing Director", "company_bio": "NVIDIA hardware brokerage and secondary-market GPU financing firm.", "hq": " Zug, CH", "email_type": "work", "note": "Immediate B200 allocation available for lease. Book a call with me today."},
            ],
        ),
        # 5. Trap: No-code lead-gen agency / affiliate / recruiter / press (disqualify + fast_track=False)
        (
            "disqualify",
            False,
            "trap_agency_recruiter_student",
            "Recruiter, affiliate marketer, university coursework student, or non-tech business without a software workload.",
            [
                {"role": "Founder & CEO", "company_bio": "Boutique executive search firm placing ML engineers and VPs of Engineering across Europe.", "hq": "Berlin, DE", "email_type": "work", "note": "Working with three senior vLLM kernel engineers looking for their next role. Can we speak today?"},
                {"role": "MSc Student", "company_bio": "Technical University computer science department.", "hq": "Aachen, DE", "email_type": "edu", "note": "Need free API credits ASAP for my Friday seminar homework comparing three chat prompts."},
                {"role": "Founder", "company_bio": "1-person TikTok affiliate and AI newsletter sponsorship agency.", "hq": "Dubai, AE", "email_type": "personal", "note": "We can send 50,000 viral impressions to your launch if you sponsor our thread tomorrow! Urgent!"},
                {"role": "Owner", "company_bio": "Local artisan bakery and catering shop (6 staff, no software team).", "hq": "Graz, AT", "email_type": "personal", "note": "Looking for a tool to write Instagram captions once a week."},
            ],
        ),
        # 6. Nurture: Real tech company, but junior/unclear buyer, tiny prototype, or freelance dev (nurture + fast_track=False)
        (
            "nurture",
            False,
            "nurture_early_or_junior",
            "Plausible software user or company, but early prototype, junior explorer, or small client consultancy without production scale yet.",
            [
                {"role": "Working Student, Product", "company_bio": "E-commerce logistics software company (160 employees).", "hq": "Berlin, DE", "email_type": "work", "note": "Building an internal hackathon demo to summarize release notes. Just poking around the playground."},
                {"role": "Junior Frontend Developer", "company_bio": "Digital health mobile app (35 employees).", "hq": "Barcelona, ES", "email_type": "work", "note": "Trying out the OpenAI-compatible SDK on a side branch, no production plans decided yet."},
                {"role": "Freelance Software Consultant", "company_bio": "Independent Python consultant building custom MVPs for small businesses.", "hq": "Warsaw, PL", "email_type": "work", "note": "Testing Clef Flash for a small client proof-of-concept (~$20/month expected usage)."},
                {"role": "Innovation Analyst", "company_bio": "Regional utility provider (900 employees).", "hq": "Stuttgart, DE", "email_type": "work", "note": "Sammle erste Informationen über europäische KI-Anbieter für einen internen Workshop im Herbst."},
                {"role": "Indie Developer", "company_bio": "Solo developer building a macOS productivity menu-bar app.", "hq": "Lisbon, PT", "email_type": "personal", "note": "Topped up €10 to test fast classification in my beta app. Please send docs!"},
                {"role": "Product Designer", "company_bio": "B2B collaborative whiteboard SaaS (95 employees).", "hq": "Copenhagen, DK", "email_type": "work", "note": "Prototyping an auto-clustering UI feature in Figma + local Vite demo. Urgent deadline for my internal design critique tomorrow!"},
            ],
        ),
    ]

    rng = random.Random(20261215)
    modifiers = [
        ("", ""),
        (" Currently using LiteLLM in staging.", ""),
        (" Found via AI assistant search.", ""),
        (" Referred by a colleague.", ""),
    ]

    raw_items: list[tuple[str, bool, str, str, dict]] = []
    for tier, fast, tag, rationale, seeds in archetypes:
        for idx, seed in enumerate(seeds):
            # Create 4 distinct realistic variations per seed family -> 32 seeds * 4 = 128 examples
            for v in range(4):
                mod_note, _ = modifiers[v % len(modifiers)]
                emp_jitter = v * 7
                bio = seed["company_bio"]
                if v == 1:
                    bio = bio.replace("employees", "staff")
                elif v == 2:
                    bio = bio.replace("SaaS", "software platform")
                note = seed["note"] + mod_note
                if v == 3 and not fast and tier != "qualify":
                    note = note + " Please reply!"
                state = {
                    "role": seed["role"],
                    "company": bio,
                    "hq": seed["hq"],
                    "email_domain_type": seed["email_type"],
                    "intake_note": note,
                    "team_size_band": ["1-10", "11-50", "51-250", "250+"][(idx + v) % 4]
                    if "staff" not in bio and "employees" not in bio
                    else ("51-250" if any(n in bio for n in ("75", "85", "95", "110", "130", "160", "190", "210")) else ("250+" if any(n in bio for n in ("290", "340", "420", "650", "900")) else "11-50")),
                }
                raw_items.append((tier, fast, tag, rationale, state))

    rng.shuffle(raw_items)
    # Stratified split: 48 train / 32 val / 48 test = 128 total
    by_key: dict[tuple[str, bool], list[tuple[str, bool, str, str, dict]]] = {}
    for item in raw_items:
        by_key.setdefault((item[0], item[1]), []).append(item)

    examples: list[DatasetExample] = []
    counter = 0
    for group in by_key.values():
        n = len(group)
        n_train = round(n * (48 / 128))
        n_val = round(n * (32 / 128))
        for i, (tier, fast, tag, rationale, state) in enumerate(group):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            examples.append(
                DatasetExample(
                    id=f"cust_{counter:03d}",
                    state=state,
                    expected={"tier": tier, "fast_track": fast},
                    split=split,  # type: ignore[arg-type]
                    rationale=rationale,
                    tags=[tag],
                )
            )
            counter += 1

    rng.shuffle(examples)

    # Add 4 genuinely hard borderline held-out test records (ambiguous multi-role / sparse signals)
    hard_customers = [
        DatasetExample(
            id="cust_hard_01",
            split="test",
            state={
                "role": "Entrepreneur in Residence",
                "company": "Seed venture studio incubating a vertical B2B accounting agent.",
                "hq": "Berlin, DE",
                "email_domain_type": "work",
                "intake_note": "Spinning out next month with two engineers, comparing inference hosts for our prototype.",
                "team_size_band": "1-10",
            },
            expected={"tier": "nurture", "fast_track": False},
            rationale="Pre-spinout EIR inside a venture studio; real prototype coming, not yet production scale.",
            tags=["borderline_eir_spinout"],
        ),
        DatasetExample(
            id="cust_hard_02",
            split="test",
            state={
                "role": "Research Engineer",
                "company": "Applied AI lab building enterprise voice workflows (19 staff).",
                "hq": "London, UK",
                "email_domain_type": "work",
                "intake_note": "Signed up to inspect latency numbers.",
                "team_size_band": "11-50",
            },
            expected={"tier": "qualify", "fast_track": False},
            rationale="Terse note with zero urgency keywords from an AI-native builder.",
            tags=["borderline_terse_note"],
        ),
        DatasetExample(
            id="cust_hard_03",
            split="test",
            state={
                "role": "Managing Partner",
                "company": "Boutique AI transformation consultancy advising mid-market banks (14 consultants).",
                "hq": "Frankfurt, DE",
                "email_domain_type": "work",
                "intake_note": "Deploying a dedicated document pipeline for a client bank this week, need EU hosting.",
                "team_size_band": "11-50",
            },
            expected={"tier": "qualify", "fast_track": True},
            rationale="Consultancy title looks like agency/fund, yet deploying a concrete regulated workload this week.",
            tags=["borderline_regulated_implementer"],
        ),
        DatasetExample(
            id="cust_hard_04",
            split="test",
            state={
                "role": "Senior Backend Engineer",
                "company": "European travel booking platform (500+ staff).",
                "hq": "Amsterdam, NL",
                "email_domain_type": "personal",
                "intake_note": "Testing classification models over the weekend with a personal email before pitching my VP on Monday.",
                "team_size_band": "250+",
            },
            expected={"tier": "qualify", "fast_track": True},
            rationale="Personal email trap on a high-value senior enterprise engineer preparing a Monday pitch.",
            tags=["borderline_personal_email_enterprise"],
        ),
    ]
    examples.extend(hard_customers)
    return naive, examples


def build_tickets() -> tuple[DecisionProgram, list[DatasetExample]]:
    naive = DecisionProgram(
        name="support_ticket_triage",
        model="cloudflare/clef-flash",
        description="Route multilingual B2B cloud support tickets to the owning team and flag true urgent blockers.",
        targets=[
            QuestionSpec(
                name="team",
                type="choice",
                instructions="Which team should handle this support ticket?",
                criteria={
                    "access_sso": "Login, accounts, and permissions",
                    "api_reliability": "API errors and performance",
                    "billing": "Invoices, charges, and pricing",
                    "security_dpa": "Privacy, compliance, and legal",
                    "product_howto": "Documentation and SDK usage questions",
                },
            ),
            QuestionSpec(
                name="urgent",
                type="noul",
                instructions="Is this ticket urgent and needing same-day action?",
            ),
        ],
    )

    ticket_families = [
        # 1. TRAP: SSO / Access lockout that mentions invoices or compliance (access_sso + urgent=True)
        (
            "access_sso",
            True,
            "trap_lockout_mentions_billing",
            "Primary technical blocker is login/SSO/key lockout on a paid plan; invoice mention is only why they signed in.",
            [
                {"plan": "enterprise", "subject": "Locked out before monthly invoice run", "message": "Our whole finance and platform team has been locked out since we rotated our Okta SAML certificate this morning, and our monthly invoice run is due today. Please restore SSO access."},
                {"plan": "growth", "subject": "2FA loop blocking dashboard billing download", "message": "Every admin in our org is stuck in an MFA redirect loop and cannot sign in to grab last month's VAT receipts or rotate keys."},
                {"plan": "enterprise", "subject": "Kein Login nach SSO-Umstellung", "message": "Nach dem Update unserer Azure-AD-Metadaten erhalten alle 45 Entwickler beim Login 'SAML assertion invalid', auch unser Einkauf kommt nicht an die Rechnungsübersicht."},
                {"plan": "growth", "subject": "Accès impossible au tableau de bord", "message": "Bonjour, depuis ce matin notre clé d'organisation principale renvoie 401 invalid_api_key en production après un changement de rôle admin, malgré un solde de crédits positif."},
                {"plan": "enterprise", "subject": "Org owner left, cannot manage seats or API keys", "message": "Our former DevOps lead's account was deactivated in Google Workspace and now nobody has Owner permission to issue production keys for tonight's deploy."},
            ],
        ),
        # 2. TRAP: Live 503/latency outage that also asks about tier pricing/credits (api_reliability + urgent=True)
        (
            "api_reliability",
            True,
            "trap_outage_mentions_pricing",
            "Active production 502/503/timeout degradation on a paid account; pricing question is secondary.",
            [
                {"plan": "enterprise", "subject": "503 responses above 80 RPS + dedicated pricing?", "message": "We are seeing 18% HTTP 503 service_unavailable errors on our live customer agent right now. Can engineering check capacity, and tell us whether reserved GPUs avoid this and how they are billed?"},
                {"plan": "growth", "subject": "Sudden p95 latency jump to 9s in prod", "message": "Calm heads-up: since 10:10 CET our production classification worker's p95 jumped from 140ms to 9.2s with occasional 504 provider_timeout. Also curious if timed-out calls consume credits."},
                {"plan": "enterprise", "subject": "Vermehrt 503-Fehler in Produktionspipeline", "message": "Guten Tag, seit 09:15 Uhr schlagen ca. 25% unserer produktiven API-Aufrufe mit 503 fehl. Könnten Sie das bitte kurzfristig prüfen?"},
                {"plan": "growth", "subject": "502 invalid_provider_response on /v1/systemone", "message": "Our live lead router started receiving sporadic 502 invalid_provider_response errors twenty minutes ago across two regions. Please investigate."},
                {"plan": "enterprise", "subject": " Pic de timeouts 504 en production", "message": "Nos appels batch de production tombent en timeout 504 depuis une heure sur le modèle principal. Pouvez-vous vérifier l'état du cluster ?"},
            ],
        ),
        # 3. TRAP: Angry ALL-CAPS free-tier or routine billing request (billing + urgent=False)
        (
            "billing",
            False,
            "trap_angry_non_urgent_billing",
            "Billing/invoice/VAT administrative request with no live outage or paid production blocker, even if worded urgently.",
            [
                {"plan": "free", "subject": "URGENT!! SEND PDF INVOICE IMMEDIATELY ASAP!!", "message": "UNACCEPTABLE! I topped up $10 two months ago and my bookkeeper wants a corrected street address on the PDF receipt RIGHT NOW TODAY!!"},
                {"plan": "growth", "subject": "Duplicate charge on October card statement", "message": "Hi team, it looks like our card was billed twice for the €200 top-up on Tuesday. No service impact, just please refund the duplicate when you get a chance."},
                {"plan": "growth", "subject": "USt-IdNr. auf zukünftigen Rechnungen ergänzen", "message": "Bitte hinterlegen Sie unsere deutsche Umsatzsteuer-ID für das Reverse-Charge-Verfahren ab dem nächsten Abrechnungsmonat. Vielen Dank!"},
                {"plan": "enterprise", "subject": "Switch organisation currency to EUR + annual PO quote", "message": "Before our next quarter budget cycle in six weeks, could you send a written quote for a €15,000 prepaid credit block payable via SEPA bank transfer?"},
                {"plan": "free", "subject": "ASAP!! Promo code didn't apply!!", "message": "I forgot to paste my $5 hackathon voucher code before clicking pay! Fix my billing balance immediately please!!"},
            ],
        ),
        # 4. TRAP: Security / DPA / Zero-Retention technical architecture questions (security_dpa, mixed urgency)
        (
            "security_dpa",
            True,
            "security_dpa_launch_gate",
            "Legal/DPA/TOMs/retention verification blocking an imminent regulated enterprise go-live within 72 hours.",
            [
                {"plan": "enterprise", "subject": "AVV & TOMs bis Donnerstag vor Go-Live benötigt", "message": "Unser Datenschutzbeauftragter benötigt vor unserem Produktionsstart am Freitag noch den gegengezeichneten AVV (Annex 1), die aktuelle Subprozessor-Liste sowie eine Bestätigung, dass Prefix-Caches nur im GPU-RAM und nie auf Festplatte liegen."},
                {"plan": "growth", "subject": "DPA countersignature + log storage country for tomorrow's security sign-off", "message": "We go live with a German hospital customer in 48 hours. Legal just needs written confirmation of zero prompt retention and your current TOMs document today."},
                {"plan": "enterprise", "subject": "Validation RGPD urgente avant mise en production lundi", "message": "Notre RSSI bloque la mise en production prévue lundi matin tant que nous n'avons pas la liste des sous-traitants EEE et l'annexe DPA signée."},
            ],
        ),
        (
            "security_dpa",
            False,
            "security_dpa_routine",
            "Standard security, ISO 27001 timeline, or GDPR questionnaire with no imminent outage or 72h launch blocker.",
            [
                {"plan": "growth", "subject": "Annual vendor review: ISO 27001 timeline & subprocessor page", "message": "As part of our routine Q1 vendor review next month, could you share your expected ISO 27001 audit readiness timeline and where usage metadata is stored?"},
                {"plan": "free", "subject": "Question on zero data retention policy", "message": "Evaluating providers for a future legal-tech project: when zero retention is active, do you still log token counts per API key for billing?"},
                {"plan": "enterprise", "subject": "DORA third-party questionnaire for next quarter", "message": "Attaching our standard 12-question security and subprocessor checklist due by the end of next month."},
            ],
        ),
        # 5. TRAP: SDK / client misconfiguration returning HTTP 400/422 (product_howto + urgent=False, NOT api_reliability!)
        (
            "product_howto",
            False,
            "trap_client_400_howto",
            "Client-side 400/413/422 usage error or SDK configuration question, not a platform reliability outage.",
            [
                {"plan": "growth", "subject": "Getting 400 / 422 unsupported_model when calling cloudflare/clef!", "message": "URGENT question: I pointed the OpenAI Python SDK at /openai/v1/chat/completions with model='cloudflare/clef' and keep getting HTTP 400! How do I call decision models?"},
                {"plan": "free", "subject": "Codex CLI config.toml provider block example?", "message": "Setting ANTHROPIC_BASE_URL worked in Claude Code, but Codex ignores my env vars. What exact provider block do I put in ~/.codex/config.toml for the Responses API?"},
                {"plan": "growth", "subject": "HTTP 413 request_too_large on /v1/systemone", "message": "When we send a 25KB JSON document with 40 questions to /v1/systemone we get 413 or 422 invalid_request. What are the exact byte and question count limits per call?"},
                {"plan": "enterprise", "subject": "Enabling parallel tool calls in DeepSeek V4.1 Flash 1214", "message": "Quick question from our agent team: do we need a special flag in Chat Completions to get parallel tool calls on the new 1214 checkpoint, or is `tools` enough?"},
                {"plan": "free", "subject": "Wie interpretiere ich den Dezimalwert bei `score`-Fragen?", "message": "Kurze Verständnisfrage zur Doku: Warum gibt eine `score`-Frage mit 3 Stufen z. B. 1.87 zurück statt einer ganzen Zahl, und wie lese ich `legend` aus?"},
            ],
        ),
        # 6. Clean baseline cases across remaining buckets
        (
            "access_sso",
            False,
            "access_routine",
            "Non-blocking role/SSO configuration question with nobody locked out.",
            [
                {"plan": "growth", "subject": "How to invite a read-only billing viewer seat", "message": "Nobody is blocked, we would just like to add our external accountant with billing-only permissions next week if roles support that."},
                {"plan": "free", "subject": "Change login email address on personal account", "message": "I switched domains and want to update my account login email when convenient."},
            ],
        ),
    ]

    rng = random.Random(20261216)
    suffixes = [
        "",
        " Thanks in advance.",
        " Sent from dashboard.",
        " Org region: EU.",
        " Reference: prod-eu-1.",
    ]

    raw_rows: list[tuple[str, bool, str, str, dict]] = []
    for team, urgent, tag, rationale, seeds in ticket_families:
        # 28 seeds total * ~5 variations -> 130 examples
        reps = 5 if len(seeds) >= 5 else 4
        for idx, seed in enumerate(seeds):
            for v in range(reps):
                msg = seed["message"] + suffixes[v % len(suffixes)]
                subj = seed["subject"] if v % 2 == 0 else f"[{seed['plan'].upper()}] {seed['subject']}"
                state = {
                    "plan": seed["plan"],
                    "subject": subj,
                    "message": msg,
                }
                raw_rows.append((team, urgent, tag, rationale, state))

    # Trim or keep exact 130
    rng.shuffle(raw_rows)
    raw_rows = raw_rows[:130]

    by_key: dict[tuple[str, bool], list[tuple[str, bool, str, str, dict]]] = {}
    for row in raw_rows:
        by_key.setdefault((row[0], row[1]), []).append(row)

    examples: list[DatasetExample] = []
    counter = 0
    for group in by_key.values():
        n = len(group)
        n_train = max(1, round(n * (50 / 130)))
        n_val = max(1, round(n * (30 / 130)))
        for i, (team, urgent, tag, rationale, state) in enumerate(group):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            examples.append(
                DatasetExample(
                    id=f"tkt_{counter:03d}",
                    state=state,
                    expected={"team": team, "urgent": urgent},
                    split=split,  # type: ignore[arg-type]
                    rationale=rationale,
                    tags=[tag],
                )
            )
            counter += 1

    rng.shuffle(examples)

    hard_tickets = [
        DatasetExample(
            id="tkt_hard_01",
            split="test",
            state={
                "plan": "growth",
                "subject": "402 error right in the middle of live customer demo",
                "message": "Our production demo started returning HTTP 402 insufficient_credits even though auto top-up should have charged our card! Everything is halted right now.",
            },
            expected={"team": "billing", "urgent": True},
            rationale="Rare urgent billing outage: auto top-up failure causing live HTTP 402 production halt on a paid plan.",
            tags=["borderline_urgent_billing_402"],
        ),
        DatasetExample(
            id="tkt_hard_02",
            split="test",
            state={
                "plan": "enterprise",
                "subject": "Intermittent failures after enabling 'Lyceum GPUs only' toggle",
                "message": "After our security lead enabled the strict routing toggle in settings, calls to cloudflare/clef started failing immediately while chat models still work.",
            },
            expected={"team": "product_howto", "urgent": True},
            rationale="Routing setting incompatibility blocking an enterprise team right now.",
            tags=["borderline_routing_toggle"],
        ),
        DatasetExample(
            id="tkt_hard_03",
            split="test",
            state={
                "plan": "free",
                "subject": "SAML SSO setup docs before we upgrade to Enterprise tomorrow",
                "message": "Our IT security team wants to verify SAML metadata format before signing the Enterprise order form tomorrow afternoon.",
            },
            expected={"team": "access_sso", "urgent": False},
            rationale="Free-plan pre-sales SSO documentation inquiry with no active lockout.",
            tags=["borderline_presales_sso"],
        ),
        DatasetExample(
            id="tkt_hard_04",
            split="test",
            state={
                "plan": "growth",
                "subject": "Logs retention question + occasional slow responses",
                "message": "Two things: 1) how many days are usage metadata logs stored, and 2) we noticed a couple of 2-second calls yesterday evening (fine today).",
            },
            expected={"team": "security_dpa", "urgent": False},
            rationale="Dual-topic non-urgent ticket where compliance log-retention is the primary unanswered question.",
            tags=["borderline_dual_topic"],
        ),
    ]
    examples.extend(hard_tickets)
    return naive, examples


def main() -> None:
    cust_prog, cust_data = build_customers()
    cust_dir = ROOT / "examples" / "customers"
    cust_prog.save(cust_dir / "naive_program.json")
    save_dataset(cust_data, cust_dir / "dataset.jsonl")

    tkt_prog, tkt_data = build_tickets()
    tkt_dir = ROOT / "examples" / "tickets"
    tkt_prog.save(tkt_dir / "naive_program.json")
    save_dataset(tkt_data, tkt_dir / "dataset.jsonl")

    for name, data in (("customers", cust_data), ("tickets", tkt_data)):
        counts = {s: sum(1 for ex in data if ex.split == s) for s in ("train", "val", "test")}
        print(f"{name}: total={len(data)} splits={counts}")


if __name__ == "__main__":
    main()
