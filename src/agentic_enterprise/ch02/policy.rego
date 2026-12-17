# Listing 2.3 (Chapter 2): Rego default-deny policy for agent tool calls.
#
# Policy engines let security teams change rules without redeploying
# agent code. Open Policy Agent evaluates this declarative policy
# against metadata that inspectors extract from syntax trees.
# Input shape:
#   {"imports": ["math"], "shell_binary": "ls",
#    "file_path": "/workspace/ephemeral/out.txt"}
# The Python engine in listing_2_3_policy_engine.py implements identical
# semantics for environments without OPA installed.
package agent.guardrails

default allow := false

allowed_imports := {"math", "statistics", "datetime", "json"}
blocked_binaries := {"curl", "wget", "nc", "ssh", "scp"}

allow if {
	every imp in input.imports { imp in allowed_imports }
	not input.shell_binary in blocked_binaries
	startswith(input.file_path, "/workspace/ephemeral/")
}

# Human-readable denial reasons, mirroring the Python engine's output.
deny contains msg if {
	some imp in input.imports
	not imp in allowed_imports
	msg := sprintf("import not allowlisted: %s", [imp])
}

deny contains msg if {
	input.shell_binary in blocked_binaries
	msg := sprintf("shell binary blocked: %s", [input.shell_binary])
}

deny contains msg if {
	not startswith(input.file_path, "/workspace/ephemeral/")
	msg := sprintf("file path outside ephemeral workspace: %s", [input.file_path])
}
