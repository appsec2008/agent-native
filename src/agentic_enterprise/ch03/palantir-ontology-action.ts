// Listing 3.5. Palantir AIP ontology action with input validation,
// precondition checks, and write-back logic (section 3.5).
//
// TypeScript text mirroring the chapter listing. The runnable stdlib
// implementation of the same action (object graph in SQLite, permission-
// filtered action discovery, validation, preconditions checked inside the
// write transaction, atomic write-back) is listing_3_5_ontology_action.py.

import { Action, OntologyObject, ValidationResult } from "@palantir/aip";

interface EmergencyMaintenanceInput {
  unitId: string;
  durationHours: number;
  reason: string;
}

export const emergencyMaintenance: Action<EmergencyMaintenanceInput> = {
  name: "emergency-maintenance",
  description:
    "Take an active unit into emergency maintenance for a bounded " +
    "duration and open a work order.",
  requiredPermission: "maintenance:invoke",

  // Typed input validation runs before any object is read.
  validate(input: EmergencyMaintenanceInput): ValidationResult {
    if (!input.unitId.trim()) return { ok: false, error: "unitId required" };
    if (!(input.durationHours > 0 && input.durationHours <= 720)) {
      return { ok: false, error: "durationHours must be in (0, 720]" };
    }
    if (input.reason.trim().length < 8) {
      return { ok: false, error: "reason must explain the emergency" };
    }
    return { ok: true };
  },

  // Preconditions: the unit exists, remains active, and accepts the
  // requested duration. A failed check aborts the transaction
  // deterministically; plant managers keep the safety envelope in code
  // that reviewers can test, not in prompt text.
  async execute(ctx, input: EmergencyMaintenanceInput) {
    const unit: OntologyObject | undefined =
      await ctx.objects.Unit.get(input.unitId);
    if (!unit) throw new Error(`unit ${input.unitId} does not exist`);
    if (unit.status !== "active") {
      throw new Error(`unit ${input.unitId} is ${unit.status}, not active`);
    }
    if (input.durationHours > unit.maxDurationHours) {
      throw new Error(
        `duration ${input.durationHours}h exceeds unit limit ` +
          `${unit.maxDurationHours}h`,
      );
    }

    // Write-back: open the work order and move the unit to maintenance
    // in one transaction.
    const workOrder = await ctx.objects.WorkOrder.create({
      unitId: input.unitId,
      action: "emergency-maintenance",
      durationHours: input.durationHours,
      reason: input.reason.trim(),
      status: "open",
      requestedBy: ctx.identity,
    });
    await unit.update({ status: "maintenance" });
    return workOrder;
  },
};
