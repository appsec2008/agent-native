/**
 * Listing 1.5 (Chapter 1): Agentforce Apex controller.
 *
 * Binds Atlas reasoning to a deterministic record change: an invocable
 * method enforces object- and field-level security with
 * WITH SECURITY_ENFORCED, checks order state and business parameters in
 * guard clauses, and commits the update in one transaction. Structured
 * errors return to the agent for the next conversational turn.
 *
 * NOTE: this Apex source mirrors listing_1_5_state_binding.py and is
 * reviewed, not executed -- Apex runs only inside a Salesforce org.
 */
public with sharing class AgentOrderBindingController {

    public class BindingRequest {
        @InvocableVariable(required=true label='Order Id')
        public Id orderId;
        @InvocableVariable(required=true label='Target Status')
        public String targetStatus;
        @InvocableVariable(label='Discount Percent')
        public Integer discountPct;
    }

    public class BindingResult {
        @InvocableVariable(label='Success')
        public Boolean success;
        @InvocableVariable(label='Error Code')
        public String errorCode;
        @InvocableVariable(label='Message')
        public String message;
    }

    private static final Map<String, Set<String>> TRANSITIONS =
        new Map<String, Set<String>>{
            'pending'   => new Set<String>{'confirmed', 'cancelled'},
            'confirmed' => new Set<String>{'shipped', 'cancelled'},
            'shipped'   => new Set<String>{'delivered'},
            'delivered' => new Set<String>(),
            'cancelled' => new Set<String>()
        };

    @InvocableMethod(label='Bind Order State Change'
                     description='Deterministically applies an authorised order state change proposed by the agent.')
    public static List<BindingResult> bindOrderState(List<BindingRequest> requests) {
        List<BindingResult> results = new List<BindingResult>();
        for (BindingRequest req : requests) {
            results.add(bindOne(req));
        }
        return results;
    }

    private static BindingResult bindOne(BindingRequest req) {
        BindingResult result = new BindingResult();
        // Object- and field-level security: the query fails closed if the
        // running user (the agent identity) lacks access to any field.
        List<Order> orders = [
            SELECT Id, Status, Discount_Pct__c, AccountId
            FROM Order
            WHERE Id = :req.orderId
            WITH SECURITY_ENFORCED
            LIMIT 1
            FOR UPDATE
        ];
        if (orders.isEmpty()) {
            return failure(result, 'record_not_found',
                           'Order ' + req.orderId + ' not found or not accessible.');
        }
        Order ord = orders[0];

        // Guard clause: legal state transitions only.
        Set<String> allowed = TRANSITIONS.get(ord.Status);
        if (allowed == null || !allowed.contains(req.targetStatus)) {
            return failure(result, 'illegal_transition',
                           'Order cannot move ' + ord.Status + ' -> ' +
                           req.targetStatus + '.');
        }
        // Guard clause: business parameter bounds.
        if (req.discountPct != null &&
                (req.discountPct < 0 || req.discountPct > 50)) {
            return failure(result, 'invalid_value',
                           'Discount percent must be between 0 and 50.');
        }
        // Field-level write check before any DML.
        if (!Schema.sObjectType.Order.fields.Status.isUpdateable() ||
                (req.discountPct != null &&
                 !Schema.sObjectType.Order.fields.Discount_Pct__c.isUpdateable())) {
            return failure(result, 'field_not_writable',
                           'Agent identity may not write the requested fields.');
        }

        ord.Status = req.targetStatus;
        if (req.discountPct != null) {
            ord.Discount_Pct__c = req.discountPct;
        }
        // Update and audit commit in the same transaction: if the audit
        // insert fails, the order change rolls back with it.
        Savepoint sp = Database.setSavepoint();
        try {
            update ord;
            insert new Agent_Binding_Audit__c(
                Agent_Id__c = UserInfo.getUserId(),
                Object_Name__c = 'Order',
                Record_Id__c = String.valueOf(ord.Id),
                Changes__c = JSON.serialize(new Map<String, Object>{
                    'status' => req.targetStatus,
                    'discount_pct' => req.discountPct
                })
            );
        } catch (DmlException e) {
            Database.rollback(sp);
            return failure(result, 'commit_failed', e.getMessage());
        }
        result.success = true;
        result.message = 'Order ' + ord.Id + ' moved to ' + req.targetStatus + '.';
        return result;
    }

    private static BindingResult failure(BindingResult r, String code, String msg) {
        r.success = false;
        r.errorCode = code;
        r.message = msg;
        return r;
    }
}
