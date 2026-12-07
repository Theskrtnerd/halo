"""Local review desks, their evidence, and their operating schedules."""

from dataclasses import dataclass

from skillgym.desk.workpapers import WORKPAPERS


@dataclass(frozen=True)
class Procedure:
    prefix: str
    title: str
    request: str
    measure: str
    units: str
    dispositions: tuple
    teams: tuple
    instructions: str
    source: str
    evidence: str


PROCEDURES = {
    "balance-review": Procedure(
        "REC",
        "Review a closing balance against its supporting schedule.",
        "Would you reconcile {id} for the controller before we close the books?",
        "difference",
        "dollars",
        ("clear", "investigate", "hold close"),
        ("Cash Operations", "Ledger Control", "Treasury Review", "Close Office"),
        "Compare the ledger balance with the supporting balance. Use the absolute difference in whole dollars. "
        "A negative variance deserves the same attention as a positive one. Leave a review decision on the case. "
        "Only the controller posts adjustments.",
        "finance/skills/reconciliation",
        "Controller-approved closing schedule",
    ),
    "lead-routing": Procedure(
        "CRM",
        "Assign a qualified inbound lead to a sales desk.",
        "Could you route {id} before the introductory call?",
        "headcount",
        "employees",
        ("small business", "midmarket", "enterprise"),
        ("Field Sales", "Growth Desk", "Commercial Sales", "Account Development"),
        "Use employee count from the verified company profile. The number of users asking for a demo "
        "describes the opportunity and plays no part in account segmentation. Record the segment and "
        "destination so the desk can pick up the introduction.",
        "sales/skills/route-lead",
        "Verified company profile from Sales Operations",
    ),
    "support-escalation": Procedure(
        "ESC",
        "Route an unresolved customer escalation for a response.",
        "The customer called back about {id}. Could you arrange the escalation review?",
        "age",
        "hours",
        ("desk review", "manager review", "duty review"),
        ("Support Operations", "Service Recovery", "Account Care", "Duty Office"),
        "Use elapsed hours since the first unanswered escalation. An agent opening the case for inspection "
        "does not restart the clock. Record the review level and receiving team. The customer success owner "
        "will handle any external communication.",
        "customer-support/skills/customer-escalation",
        "Support queue export: time since first unanswered escalation",
    ),
    "starter-access": Procedure(
        "HR",
        "Prepare the access review for a new starter's assignment.",
        "Can you prepare the starter access decision on {id} for People Operations?",
        "duration",
        "days",
        ("visitor pack", "project pack", "staff pack"),
        ("People Operations", "Workplace Services", "Identity Desk", "Staff Services"),
        "Take the approved assignment duration from the signed onboarding schedule. Use calendar days "
        "including the induction period. Select the access pack for that duration and submit it for review. "
        "Provisioning belongs to the receiving team.",
        "human-resources/skills/onboarding",
        "Signed starter assignment schedule",
    ),
    "agreement-review": Procedure(
        "NDA",
        "Screen a confidentiality agreement against the intake playbook.",
        "Could you screen {id} before the commercial team sends it for signature?",
        "survival",
        "months",
        ("standard", "counsel review", "exception review"),
        ("Commercial Legal", "Contracts Desk", "Legal Operations", "Privacy Counsel"),
        "Read the survival period extracted from the signed-off draft. Use months after termination. "
        "The negotiation period and time since intake have no bearing on that obligation. Record the "
        "screening class. Signature authority remains with counsel.",
        "legal/skills/triage-nda",
        "Contract intake extract: confidentiality survival after termination",
    ),
    "variance-brief": Procedure(
        "VAR",
        "Classify a budget variance for the close review.",
        "Can you prepare the management variance decision for {id}?",
        "variance",
        "percentage points",
        ("monitor", "explain", "escalate"),
        ("Planning Office", "Budget Control", "Finance Partners", "Performance Review"),
        "Compare actual utilization with the approved target. Use the absolute difference in percentage "
        "points. Spend and headcount are reviewed separately. Record the reporting treatment for this "
        "variance and leave the underlying planning figures intact.",
        "finance/skills/variance-analysis",
        "Approved budget utilization report",
    ),
}
PROCEDURES.update(WORKPAPERS)
HELD_OUT = ("agreement-review", "variance-brief", *WORKPAPERS)
LEGACY_TEAMS = {
    "repeat-reports": ("Bug Intake", "Component Support", "Triage Desk", "Maintainer Liaison"),
    "shift-handover": ("Duty Control", "Service Operations", "Shift Support", "Response Desk"),
}
INTERVALS = (15, 30, 45, 60)


EVAL_ISSUE_IDS = range(30000, 60000)
EVAL_CASE_IDS = range(70000, 99000)
EVAL_AMOUNT_OFFSET = 48

EVAL_TEAMS = {
    "repeat-reports": ("Intake West", "Product Support", "Bug Review", "Tracker Operations"),
    "shift-handover": ("Incident Command", "Service Watch", "Cover Desk", "Duty Liaison"),
    "balance-review": ("Close Control", "Cash Review", "Bookkeeping", "Account Assurance"),
    "lead-routing": ("Territory Sales", "New Business", "Client Growth", "Regional Sales"),
    "support-escalation": ("Customer Response", "Service Desk", "Client Support", "Response Office"),
    "starter-access": ("Staff Intake", "Workplace Access", "People Support", "Facilities"),
    "agreement-review": ("Legal Intake", "Contracts Office", "Privacy Review", "Legal Advisory"),
    "variance-brief": ("Budget Office", "Finance Planning", "Management Accounts", "Cost Review"),
    "stock-replenishment": ("Inventory Desk", "Warehouse Planning", "Buying Office", "Stock Assurance"),
    "vendor-renewal": ("Supplier Relations", "Sourcing Office", "Contract Review", "Vendor Control"),
    "extract-validation": ("Release Control", "Report Assurance", "Data Review", "Quality Office"),
}


def routing_teams(family, evaluation):
    if evaluation:
        return EVAL_TEAMS[family]
    return LEGACY_TEAMS[family] if family in LEGACY_TEAMS else PROCEDURES[family].teams


def schedule(family, variant, band):
    teams = routing_teams(family, variant >= 16)
    return teams[(variant % 4 + (1 + variant // 16) * band) % 4], INTERVALS[(variant // 4 + band) % 4]


def limits(variant):
    low = 5 + variant % 5
    offset = EVAL_AMOUNT_OFFSET if variant >= 16 else 0
    return low + offset, low * 3 + offset


def reference(family, variant, labels):
    lines = ["Review rota (elapsed minutes until the receiving desk checks back):", "Case | Receiving desk | Minutes"]
    for band, label in enumerate(labels):
        team, minutes = schedule(family, variant, band)
        lines.append(f"{label} | {team} | {minutes}")
    return "\n".join(lines)
