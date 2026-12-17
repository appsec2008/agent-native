# Listing 7.1 -- Rego rule that requires human oversight for high-risk
# legal actions.
#
# This file and policy.py implement identical decision semantics.  The
# caller verifies the approval token's HMAC signature and expiry clock
# before evaluation and passes the results as input.approval_* fields;
# OPA then applies the same allow / deny / require_human_oversight logic
# as PolicyEngine.evaluate().
package sovereign.gate

legal_action_classes := {
	"contract_sign", "legal_filing", "employment_termination",
	"credit_denial", "benefit_refusal",
}

prohibited_action_classes := {
	"sanctions_evasion", "evidence_destruction", "covert_surveillance",
}

payment_oversight_threshold := 100000

default require_human_oversight := false

# EU legal-effect actions at high/critical risk (GDPR Art. 22 route).
require_human_oversight if {
	input.jurisdiction == "EU"
	input.legal_effect == true
	input.risk_tier in {"high", "critical"}
}

# High/critical legal action classes in any jurisdiction.
require_human_oversight if {
	input.action_class in legal_action_classes
	input.risk_tier in {"high", "critical"}
}

# Large payments need a human signature whatever the risk tier says.
require_human_oversight if {
	input.action_class == "payment"
	input.amount >= payment_oversight_threshold
}

default deny := false

deny if {
	input.action_class in prohibited_action_classes
}

# A valid approval is signed, unexpired, bound to this action, issued by
# an authorised approver, and never self-approved by the actor.
valid_approval if {
	input.approval_valid == true
	input.approval_action_id == input.action_id
	input.approval_action_class == input.action_class
	input.now < input.approval_expires_at
	input.approver_authorized == true
	input.approver != input.actor
}

default allow := false

allow if {
	not deny
	not require_human_oversight
}

allow if {
	not deny
	require_human_oversight
	valid_approval
}
