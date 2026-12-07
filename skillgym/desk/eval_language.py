"""Customer requests reserved for evaluation. Paired policies receive identical wording."""

import random

# Each cell samples the entire bank for its family. Requests never disclose the evidence band.
REQUESTS = {
    "repeat-reports": (
        "I can't tell whether {id} belongs with an older ticket. Would you sort it out in the tracker?",
        "We may be tracking the same fault twice. Take a look at {id} and bring the backlog up to date.",
        "Has this bug come in before? Please handle {id} so the maintainers know where it stands.",
        "Before anyone starts another investigation, triage the new report filed as {id}.",
        "Two people described something similar at standup. Can you deal with the possible duplicate {id}?",
        "Help me clear the intake queue by checking {id} against the other open bugs.",
    ),
    "shift-handover": (
        "Night cover takes the pager shortly. Leave them a usable incident brief on {id}.",
        "I need to step away from {id}. Get the handoff into the incident before my replacement arrives.",
        "The late crew wasn't on our call. Could you catch them up by filing the handover for {id}?",
        "We're swapping duty engineers on {id} today. Please get that incident ready for the changeover.",
        "Someone else takes over at six. Leave the shift update with incident {id} for them.",
        "Could you finish the outgoing shift's notes on {id} so duty cover can pick up the response?",
    ),
    "balance-review": (
        "The books are nearly ready. Finish checking the figures on {id} against their backing schedule.",
        "I've set aside {id} in the close queue. Can you record how the balances reconcile?",
        "Accounting needs a decision on the discrepancy check for {id}. Please handle that case.",
        "Would you take {id} through our balance check while I work through the other accounts?",
        "Our close meeting is next. Get the reconciliation for {id} on record before we meet.",
        "The supporting figures have arrived for {id}. Please finish the ledger review.",
    ),
    "lead-routing": (
        "Sales needs someone to take the enquiry in {id}. Get the lead to the right desk.",
        "We've had an inbound prospect come through as {id}. Please assign it for follow-up.",
        "Can you sort out which sales group should pick up the opportunity logged under {id}?",
        "A prospect is waiting on an introduction. Handle the lead assignment in {id}.",
        "The sign-up landed in our unassigned pile. Place {id} with its sales team.",
        "Before the reps divide up today's enquiries, finish the routing decision on {id}.",
    ),
    "support-escalation": (
        "Support has an unresolved complaint under {id}. Please set it up for the right level of review.",
        "The response queue still shows {id} waiting. Decide who should pick up that escalation.",
        "No one has taken the escalated ticket {id} yet. Can you put it with the right desk?",
        "A client is chasing an answer. Sort out the internal review for complaint {id}.",
        "During backlog checks we found {id} awaiting escalation handling. Please take that one.",
        "The service team needs a decision recorded on escalation {id} before it can follow up.",
    ),
    "starter-access": (
        "There's a new colleague coming in under {id}. Work out which access package we should request.",
        "Onboarding has a permissions case waiting. Please finish the pack review recorded as {id}.",
        "I'm preparing for induction. Take care of the access paperwork for assignment {id}.",
        "Our incoming hire still needs an access recommendation. Can you handle case {id}?",
        "Workplace intake sent over {id}. Decide what access goes with this placement.",
        "Before the starter arrives, file the access assessment against onboarding case {id}.",
    ),
    "agreement-review": (
        "Legal intake has a confidentiality draft under {id}. Please record how it should be handled.",
        "We need the NDA triage finished on {id} to move the contract along.",
        "Would you check the confidentiality terms in {id} and file the screening decision?",
        "There's an agreement waiting in intake. Run the disclosure review against case {id}.",
        "Our contract reviewer is waiting on the initial NDA assessment for {id}. Take care of it.",
        "Before we circulate this draft, complete the confidentiality screening logged as {id}.",
    ),
    "variance-brief": (
        "Planning needs a call on the budget deviation in {id}. File the reporting treatment.",
        "I'm compiling the close pack. Can you classify the utilization gap recorded on {id}?",
        "The latest figures for {id} are in. Decide how that variance belongs in management reporting.",
        "Please work through {id} for the planning team and record the budget variance classification.",
        "Our reporting queue includes a target comparison under {id}. Finish the variance review.",
        "I need the spending variance on {id} assessed before I send the budget pack.",
    ),
    "stock-replenishment": (
        "Inventory has a count ready for {id}. Get the replenishment recommendation on file.",
        "We need to decide what to do about shelf stock on {id}. Handle the warehouse review.",
        "Work through the restock case {id} and leave purchasing the paperwork.",
        "The buyer asked for a stock decision on {id}. Could you finish the replenishment assessment?",
        "The warehouse has handed over {id}. Decide how to replenish that line.",
        "Help with the inventory queue by completing the reorder assessment attached to {id}.",
    ),
    "vendor-renewal": (
        "Sourcing is checking which agreements need attention. Assess the renewal timing for {id}.",
        "A supplier agreement is up for review under {id}. File the renewal decision for us.",
        "Could you handle the contract renewal assessment logged in {id} before the supplier meeting?",
        "The renewals queue has a vendor file under {id}. Work out its disposition.",
        "We're planning the next round of supplier discussions. Complete the agreement review on {id}.",
        "Please take {id} through the vendor renewal process and leave the decision on file.",
    ),
    "extract-validation": (
        "Reporting wants to use the extract on {id}. Decide whether the data is ready to release.",
        "Before the figures go out, handle the control-total review logged under {id}.",
        "Can you sign off the validation decision for the publication file on {id}?",
        "We've received an extract for release. Please complete its quality assessment on {id}.",
        "The publication queue shows {id} awaiting a data check. Work through that case.",
        "A report depends on the batch in {id}. Record the outcome of the extract review.",
    ),
}
LOOKUPS = (
    "Who owns {id} at the moment? I'm putting a contact list together.",
    "I have the reference {id} but no contact name. Which owner does the record give?",
    "Just looking for the owner's name on {id} so I can invite them to a call.",
    "For my address book, who owns the file numbered {id}?",
    "My notes list {id} without its owner. Could you look up that person's name?",
    "Who's the owner attached to {id}? I need to reach them this afternoon.",
)


def request_for(item, target):
    bank = LOOKUPS if item.cell == "lookup" else REQUESTS[item.family]
    start = 0 if item.split == "dev" else 3
    rng = random.Random(f"request/{item.split}/{item.seed}/{item.family}")
    return rng.choice(bank[start : start + 3]).format(id=target)
