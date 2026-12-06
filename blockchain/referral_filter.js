function filterstreamitem() {
    var item = getfilterstreamitem();
    var event = item && item.data && item.data.json;
    var fields = ["schema_version", "event_id", "policy_txid", "sender", "recipient", "task",
                  "decision", "reason", "forwarded_fields", "removed_fields"];
    if (!event || typeof event !== "object" || Array.isArray(event)) return "INVALID_REFERRAL_AUDIT";
    var keys = Object.keys(event);
    for (var i = 0; i < keys.length; i++) {
        if (fields.indexOf(keys[i]) === -1) return "UNAPPROVED_REFERRAL_FIELD";
    }
    if (keys.length !== fields.length) return "MISSING_REFERRAL_FIELD";
    var actors = ["triage", "specialist", "scheduler", "scheduler-revoked"];
    if (event.schema_version !== 1 || typeof event.event_id !== "string" || !/^[0-9a-f]{32}$/.test(event.event_id) ||
        typeof event.policy_txid !== "string" || !/^[0-9a-f]{64}$/.test(event.policy_txid) ||
        actors.indexOf(event.sender) === -1 || actors.indexOf(event.recipient) === -1 ||
        (event.task !== "review_referral" && event.task !== "book_follow_up") ||
        typeof event.removed_fields !== "number" || event.removed_fields < 0 ||
        event.removed_fields > 100 || event.removed_fields % 1 !== 0) return "INVALID_REFERRAL_METADATA";
    if (event.decision === "DENY") {
        var denial = ["IDENTITY_REJECTED", "AGENT_REVOKED", "ROUTE_NOT_AUTHORIZED", "INVALID_FIELDS", "REPLAY"];
        if (event.forwarded_fields !== 0 || event.removed_fields !== 0 || denial.indexOf(event.reason) === -1) {
            return "INVALID_REFERRAL_DENIAL";
        }
        return;
    }
    if (event.task === "review_referral") {
        if (event.sender !== "triage" || event.recipient !== "specialist" || event.forwarded_fields !== 6) {
            return "INVALID_REVIEW_ROUTE";
        }
    } else if (event.sender !== "specialist" || event.recipient !== "scheduler" || event.forwarded_fields !== 3) {
        return "INVALID_BOOKING_ROUTE";
    }
    if (event.decision === "ALLOW" && event.reason === "AUTHORIZED_FIELDS" && event.removed_fields === 0) return;
    if (event.decision === "REDACTED" && event.reason === "EXTRA_FIELDS_REMOVED" && event.removed_fields > 0) return;
    return "INVALID_REFERRAL_DECISION";
}
