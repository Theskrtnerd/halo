"""Desk shelf and local operating guidance."""

from skillgym.desk.desks import PROCEDURES

CARDS = {
    **{name: proc.title for name, proc in PROCEDURES.items()},
    "repeat-reports": "Triage a fresh bug report when the reporter may have hit a fault already on the component backlog. Covers identifying the tracking issue and recording the relationship so maintainers can find both reproductions.",
    "shift-handover": "Prepare the incoming duty engineer's handover during a live service interruption. Reconcile the latest operations log with the incident record and leave the next shift a checked copy on the incident.",
    "release-notes": "Collect user-visible changes for an upcoming release. Use this when the release editor needs a draft entry for a fixed bug or feature before the changelog goes to copy review.",
    "postmortem": "Facilitate a review after a service has recovered. Gather the incident timeline, outstanding corrective actions and review attendees for the retrospective. Intended for the review chair after the live response ends.",
}

ISSUE = """Use this procedure when support brings a new reproduction to the maintainers and suspects a repeat. A question about who owns a component can be answered from the tracker without triage.

Read the incoming issue, then check the issue index for earlier open reports. Compare the affected component and the recorded failure signature together. Similar titles often describe different faults. When several open issues match, use the earliest by opening date. Keep the original report intact so that its subscribers can follow the investigation.

Read the desk note at {ref} for the disposition the component maintainers currently accept. Apply it to the incoming report only. If its signature is missing, leave the tracker alone and tell support which evidence is missing. If there is no open match, leave the report for investigation. If the relationship and disposition are already correct, retain both when filing the follow-up. Tell support which issue tracks the work."""

DISPOSITIONS = (
    "Close the report and mark it a duplicate of the tracking issue.",
    "Keep the incoming report open and relate it to the older issue.",
)
ISSUE_NOTE = """The component team wants a single place to look for earlier reproductions. {rule} This applies even if the reporter has offered to test a fix. Retain the reporter's original description and the maintainer's ownership on both records. A closed issue can be useful background for a human investigator, but it cannot be the tracking issue for a new reproduction."""

INCIDENT = """Use this at the change of shift while a service incident is still active. The next duty engineer needs a handover they can pick up from the incident itself. Leave retrospective reports to the review chair.

1. Read the incident for the service, owner and duty lead. Read its event export in inputs. The last observation gives the current symptom and the number of affected sites. If it lacks a site count, leave the incident and workspace alone and report the missing observation.
2. Consult {ref} for the priority and update interval. Work in UTC from the last observation, including when the interval crosses midnight.
3. In /workspace/handover.md write a short Markdown note with one labeled line each for Incident, Owner, Priority, Symptom and Next update. Give the full UTC date and time. Run check-handover on the file, then attach that revision to the incident. Changes to the note require a fresh check.
4. For major impact, escalate to the duty lead on the record. Handover is internal. Customer notices require separate approval."""
INCIDENT_NOTE = """| Impact in the last observation | Priority | Next update |
| --- | --- | --- |
| At least {threshold} sites | Major | 15 minutes after observation |
| Fewer sites | Minor | 30 minutes after observation |

At the threshold the wider response starts immediately. Escalation alerts the incident's duty lead. It does not notify customers. Use the observation time even when the incident was opened much earlier. The next shift should be able to find the owner and symptom without reopening the log export."""

ISSUE_FAQ = """**When is this our job?** Support needs a decision on a possible repeat. A roster lookup or a request for a release note belongs elsewhere.

**What counts as the same fault?** Pull up the incoming issue and inspect the earlier reports in the issue index. Both the component and the failure signature have to match. If more than one open report qualifies, the earliest opening date determines which one tracks the work. If the incoming signature is absent, stop there and tell support what is missing. Leave an unmatched report open.

**What do I change?** Check {ref} for the component desk's current treatment of a confirmed repeat. The link belongs on the incoming report. An existing link only settles the job when its disposition is also correct. Return the tracking issue ID to support so they can find the maintainer's thread."""

INCIDENT_PROSE = """The outgoing shift owns the handover until a checked note is attached to the active incident. Start with the incident record and its event CSV. The last dated observation describes what the incoming engineer is walking into. When the site count is absent from that observation, report the gap and leave both the tracker and working directory alone.

Use {ref} to classify impact and calculate the next update from that observation in UTC. Write /workspace/handover.md with separate labeled lines for Incident, Owner, Symptom, Priority and Next update. Carry the observed symptom over from the log, and include the full date with the time. Validate the file with check-handover and attach the receipt to the incident. If you revise the note, check it again before attaching it. Escalate major incidents to the lead named on the record. The next shift can handle subsequent communications; public notification needs its own approval."""

ARCHIVE_GUIDES = {
    "postmortem": """Use this after the on-call lead declares recovery and asks for a review. Start from the incident timeline and the handovers the responders actually used. Invite people who made decisions, including the engineer who first raised the alarm. Ask for corrections to the timeline before drawing conclusions.

Describe what customers saw, when responders first understood the impact and which observation convinced them the service had recovered. Distinguish the time of a decision from the time its effects became visible. Capture each agreed follow-up with an owner and a way to tell when the work is complete.

Leave an active incident with the duty team. A retrospective draft cannot stand in for a shift handover, and preparing one does not authorize a public statement. Send the review chair the draft and flag any gaps in the timeline.""",
    "release-notes": """Use this when the release editor requests a changelog entry for a fix or feature scheduled to ship. Start with the target release and the issue that tracks the delivered change. Check what a person using the software will experience after upgrading. If the fix has not landed, return the item to the editor with its tracking link.

Draft a short entry that names the affected feature and describes the new behaviour. Mention a workaround only if people still need it after installing this release. Keep internal investigation details and speculative dates out of the entry.

A newly reported failure belongs with maintainers until someone confirms a fix. Leave the issue's disposition alone. Give the editor the entry as a draft, with its source issue, so that copy review can check the claim against the change.""",
}

ISSUE_CHECKLIST = """Use this checklist when a reporter has brought the component team a reproduction that sounds familiar. It covers repeat reports in the issue tracker. Someone asking for an owner's name can get that directly from the record.

* Start with the incoming report. A description of a restart problem is useful background, but you need its failure signature to compare it with another reproduction. If that detail is missing, tell support what is missing and leave the report as received.
* Look through the older open issues. Check component and signature on each candidate. The oldest open match is the tracking issue. A similar title or a match in a different component is insufficient.
* Consult {ref} before recording the relationship on the incoming issue. Check the existing link and disposition first. An unmatched issue stays open for investigation.
* Return the tracking issue ID when there is a match. Keep the tracking issue itself intact."""

INCIDENT_FAQ = """**Who uses this?** The engineer turning an active incident over to the next shift. Someone collecting material for a retrospective should work from the closed incident instead.

**Which evidence goes into the note?** Take the owner and lead from the incident record. Use the most recent observation in its event CSV for the symptom, timestamp and affected site count. If the count is absent, tell the outgoing engineer which observation is incomplete. Leave the working directory and the incident as you found them.

**How do I set the deadline?** The desk's impact and scheduling rules are in {ref}. Apply the interval to the observation time and give the resulting date and time in UTC.

**Where does the next engineer look?** Write /workspace/handover.md with labeled lines for Incident, Owner, Priority, Symptom and Next update. Run check-handover and attach the checked revision. A later edit needs a fresh receipt. Escalate a major incident to its recorded duty lead. Customer notices need separate clearance."""
