"""Domain vocabulary for forms, ledgers and user requests."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    name: str
    split: str
    record: str
    metric: str
    category: str
    intents: tuple[str, ...]

    @property
    def key(self):
        return "record_id"

    @property
    def destination(self):
        return "destination"

    @property
    def dispatch(self):
        return "route_record"


def domain(split, vocabulary, intents):
    name, record, metric, category = vocabulary.split()
    return Domain(name, split, record, metric, category, tuple(intents.split("|")))


DOMAINS = (
    domain(
        "train",
        "refund receipt cents tender",
        "reverse a card charge|issue store credit|replace a lost voucher|cancel a pending refund",
    ),
    domain(
        "train",
        "inventory lot units warehouse",
        "recount the stock|transfer the goods|retire the batch|reserve the last units",
    ),
    domain(
        "train",
        "access badge days clearance",
        "renew building access|replace a lost pass|suspend entry rights|change the access zone",
    ),
    domain(
        "train",
        "printing proof pages finish",
        "order a reprint|change the binding|approve the artwork|withdraw the print order",
    ),
    domain(
        "train",
        "library loan days collection",
        "extend the loan|recall the book|waive the late fee|record a lost copy",
    ),
    domain(
        "train",
        "repairs ticket hours trade",
        "schedule a visit|replace a faulty part|reopen the repair|cancel the visit",
    ),
    domain(
        "dev",
        "expense claim cents cost_center",
        "pay the reimbursement|correct the submitted amount|reopen the expense review|withdraw the expense",
    ),
    domain(
        "dev",
        "appointment booking minutes clinic",
        "move the visit to another date|extend the visit duration|cancel the reservation|change the assigned clinician",
    ),
    domain(
        "dev",
        "incident alert severity service",
        "assign the initial responder|reopen the investigation|hand over the incident|close the investigation",
    ),
    domain(
        "test",
        "vendor contract days region",
        "renew the agreement|amend the terms|activate the agreement|terminate the agreement",
    ),
    domain(
        "test",
        "moderation appeal reports channel",
        "reconsider the decision|transfer the review|withdraw the appeal|escalate the dispute",
    ),
    domain(
        "test",
        "freight manifest kilograms carrier",
        "release the shipment|divert the cargo|recall the shipment|split the consignment",
    ),
)


# Each worksheet belongs to the desk named in the request.
WORKSHEETS = {
    "refund": "refund ledger",
    "inventory": "warehouse tally",
    "access": "access review sheet",
    "printing": "production sheet",
    "library": "circulation ledger",
    "repairs": "service log",
    "expense": "expense ledger",
    "appointment": "clinic allocation sheet",
    "incident": "response log",
    "vendor": "contract ledger",
    "moderation": "review log",
    "freight": "shipping tally",
}


# The requester describes the desired outcome in their own vocabulary. These
# phrases are independent of the procedural descriptions shown on the shelf.
REQUESTS = {
    "refund": (
        "put the money back on my card|undo the card payment",
        "give me credit for my next order|put the amount on my store balance",
        "send another copy of my missing voucher|replace the coupon I misplaced",
        "stop the refund before it goes out|withdraw my pending repayment",
    ),
    "inventory": (
        "check how many pieces are really there|count the remaining units again",
        "move these units to another warehouse|send this batch to the next depot",
        "take this lot out of circulation|remove this batch from our usable stock",
        "set the remaining pieces aside|hold what's left for my order",
    ),
    "access": (
        "extend the expiry on my pass|keep my existing badge valid longer",
        "issue another badge for the one I lost|get me a replacement entry pass",
        "temporarily turn off my badge|freeze entry privileges for now",
        "switch the rooms my pass opens|update which floors I can enter",
    ),
    "printing": (
        "run another set from the same artwork|print more copies of this job",
        "switch how the pages are fastened|use a different binding on this batch",
        "sign off on the proof|clear this design for production",
        "pull this job from the presses|stop the print order",
    ),
    "library": (
        "give me more time with this book|push my return date back",
        "ask the borrower to return this title|call this volume back early",
        "remove the overdue charge|forgive the fine on this loan",
        "mark this copy as lost|record that I cannot find the borrowed book",
    ),
    "repairs": (
        "book someone to come out|arrange a technician visit",
        "swap out the broken component|fit a replacement for the failed part",
        "put this repair back on the work list|restart work on the closed ticket",
        "call off the technician appointment|remove the upcoming service visit",
    ),
    "expense": (
        "send me the money for this expense|reimburse what I paid",
        "fix the total I submitted|change the amount on my expense report",
        "put the closed claim back under review|have the desk look at my closed expense again",
        "pull my claim from consideration|cancel this expense request",
    ),
    "appointment": (
        "switch my appointment to a different day|reschedule my visit",
        "give me a longer slot on the same day|add time to my existing visit",
        "free up my slot entirely|call off my appointment",
        "switch who sees me at the clinic|assign a different practitioner to my visit",
    ),
    "incident": (
        "get the first responder assigned|put someone on this new alert",
        "start investigating this closed alert again|bring the resolved incident back into review",
        "pass this ongoing issue to the next shift|transfer responsibility for the active incident",
        "wrap up the active investigation|mark the incident resolved",
    ),
    "vendor": (
        "extend our existing supplier agreement|keep the contract running another term",
        "revise the commercial terms|update the clauses we agreed on",
        "put the signed contract into effect|start the supplier agreement",
        "end the supplier arrangement|bring the contract to a close",
    ),
    "moderation": (
        "look at the ruling again|give the disputed decision another review",
        "send this review to another team|hand the appeal to a different desk",
        "take my objection back|remove this appeal from review",
        "send this dispute to a senior reviewer|raise the appeal to the next level",
    ),
    "freight": (
        "clear the load for departure|let the consignment go",
        "send the load to a different depot|reroute this shipment",
        "bring the dispatched goods back|call the consignment back",
        "divide the load into separate shipments|break this consignment into two parts",
    ),
}

# Cross-references between neighbouring desks describe the excluded outcome.
# The requester and the scope note use independent sentences.
SCOPE_NOTES = {
    "refund": (
        "refunding money after a card payment",
        "putting credit on the store balance",
        "replacing a misplaced coupon or missing voucher",
        "stopping a pending refund or repayment",
    ),
    "inventory": (
        "counting remaining stock pieces again",
        "sending units to another warehouse or depot",
        "taking a batch out of circulation",
        "holding remaining pieces for an order",
    ),
    "access": (
        "keeping a badge valid past expiry",
        "replacing a lost badge or entry pass",
        "freezing badge entry privileges",
        "changing accessible floors and rooms",
    ),
    "printing": (
        "printing more copies from existing artwork",
        "switching the binding of fastened pages",
        "clearing proof artwork for production",
        "stopping a print job on the presses",
    ),
    "library": (
        "pushing back a book return date",
        "calling a borrowed volume back early",
        "forgiving an overdue fine or charge",
        "reporting a lost borrowed copy",
    ),
    "repairs": (
        "booking a technician for a service visit",
        "replacing a broken component or failed part",
        "restarting work on a closed repair ticket",
        "calling off an upcoming technician appointment",
    ),
    "expense": (
        "returning money paid for an expense",
        "correcting the submitted expense report total",
        "reviewing an already closed expense claim",
        "pulling a claim or cancelling an expense request",
    ),
    "appointment": (
        "switching a visit to a different day",
        "adding time to an existing appointment slot",
        "giving up a slot or calling off a visit",
        "assigning a different clinic practitioner",
    ),
    "incident": (
        "assigning someone to a new alert as first responder",
        "investigating a closed or resolved incident again",
        "transferring an active issue to the next shift",
        "marking an active investigation resolved",
    ),
}
