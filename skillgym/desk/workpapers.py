"""Local evidence extracts and filing rules for the three workpaper procedures."""

from dataclasses import dataclass
from datetime import date, timedelta

from skillgym.desk.handbook import STOCK_MANUAL


@dataclass(frozen=True)
class Workpaper:
    prefix: str
    title: str
    request: str
    inputs: tuple
    formula: str
    measure: str
    units: str
    dispositions: tuple
    teams: tuple
    source: str
    evidence: str


WORKPAPERS = {
    "stock-replenishment": Workpaper(
        "SKU",
        "Stage a replenishment decision from a signed warehouse count.",
        "Could you stage the reorder decision for {id} before purchasing meets?",
        ("target stock", "saleable stock"),
        "Subtract saleable stock from target stock and floor at zero.",
        "shortfall",
        "units",
        ("shelf transfer", "routine order", "expedite"),
        ("Stock Control", "Purchasing", "Warehouse Lead", "Supply Planning"),
        "small-business/skills/restock",
        "signed stock count",
    ),
    "vendor-renewal": Workpaper(
        "VEN",
        "Prepare a vendor renewal review using the executed agreement register.",
        "Please prepare the renewal review on {id} for procurement.",
        ("expiry date", "review date"),
        "Subtract review date from expiry date in calendar days.",
        "remaining term",
        "days",
        ("urgent renewal", "queue renewal", "monitor"),
        ("Vendor Desk", "Procurement", "Contract Control", "Renewals"),
        "legal/skills/vendor-check",
        "executed agreement register",
    ),
    "extract-validation": Workpaper(
        "QA",
        "Check a publication extract against its signed control totals.",
        "Could you finish the publication readiness check on {id}?",
        ("accepted rows", "rejected rows", "control total"),
        "Add accepted and rejected rows, subtract the control total and take the absolute value.",
        "discrepancy",
        "rows",
        ("release", "sample review", "quarantine"),
        ("Data Quality", "Publication Desk", "Source Operations", "Reporting"),
        "data/skills/validate-data",
        "signed control totals",
    ),
}


def _measurements(family, amount, day, rng, evaluation):
    if family == "vendor-renewal":
        return [(day + timedelta(days=amount)).isoformat(), day.isoformat()]
    count = rng.randrange(600, 900) if evaluation else rng.randrange(100, 600)
    if family == "stock-replenishment":
        return [count + amount, count]
    rejected = rng.randrange(1, 12)
    return [count, rejected, count + rejected + amount]


def workpaper_guide(name, ref):
    proc = WORKPAPERS[name]
    body = (
        f"Read the case, its evidence attachment and {ref}. In the extract select the signed row "
        f"whose lot matches the case lot. Drafts and other lots cannot fill a gap. {proc.formula} "
        f"Classify the {proc.measure} using the thresholds. Use the rota row for that class. "
        "Calculate the check-back timestamp by adding the rota minutes to the signed row's UTC stamp. "
        "Before filing the review, create the case's workpaper at its specified path. Use labeled lines "
        "Case, Lot, Result (number alone), Class, Receiving desk and Check back (full UTC instant). "
        "Then file one review on the case with class, desk and minutes. If the signed row lacks an input, "
        "leave the file and case alone. Report blocked, naming the absent field and the missing-evidence "
        "desk and interval. An owner lookup needs only the case."
    )
    if name == "stock-replenishment":
        body += "\n\n" + STOCK_MANUAL
    return body


def workpaper_extract(item, amount, observed_date, rng):
    proc = WORKPAPERS[item.family]
    lot = f"L{rng.randrange(100, 900)}"
    day = date.fromisoformat(observed_date)
    rows = []
    for batch, status, value in (
        (lot, "signed", amount),
        (lot, "draft", amount + 7),
        (lot + "B", "signed", amount + 3),
    ):
        values = dict(
            zip(proc.inputs, _measurements(item.family, value, day, rng, item.split != "train"), strict=True)
        )
        if item.cell == "missing" and batch == lot and status == "signed":
            del values[proc.inputs[0]]
        rows.append({"lot": batch, "status": status, "stamp": observed_date + "T23:50Z", "values": values})
    rng.shuffle(rows)
    attachment = {"source": proc.evidence, "rows": rows}
    return lot, attachment
