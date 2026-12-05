function filterstreamitem() {
    var item = getfilterstreamitem();
    var event = item && item.data && item.data.json;
    if (!event || typeof event !== "object" || Array.isArray(event)) return "INVALID_AUDIT_JSON";
    var fields = ["schema_version", "event_type", "demo_run_id", "country_code",
                  "catalog_id", "policy_txid", "decision", "reason_code"];
    var keys = Object.keys(event);
    for (var i = 0; i < keys.length; i++) {
        if (fields.indexOf(keys[i]) === -1) return "UNAPPROVED_AUDIT_FIELD";
    }
    for (var j = 0; j < fields.length; j++) {
        if (!Object.prototype.hasOwnProperty.call(event, fields[j])) return "MISSING_REQUIRED_FIELD";
    }
    if (event.schema_version !== 1 ||
        typeof event.demo_run_id !== "string" || !/^[0-9a-f]{32}$/.test(event.demo_run_id) ||
        typeof event.policy_txid !== "string" || !/^[0-9a-f]{64}$/.test(event.policy_txid) ||
        typeof event.country_code !== "string" || !/^[A-Z]{2}$/.test(event.country_code)) {
        return "INVALID_AUDIT_VALUE";
    }
    if (event.event_type === "CATALOG_COMPARISON") {
        if (event.catalog_id !== "GLOBAL_REFERENCE") return "CATALOG_NOT_ALLOWED";
        if (event.decision !== "COMPARISON" || event.reason_code !== "REFERENCE_ONLY") return "INVALID_DECISION";
        return;
    }
    if (event.event_type !== "GOVERNANCE_REQUEST" && event.event_type !== "CATALOG_LOOKUP") {
        return "INVALID_EVENT_TYPE";
    }
    if (event.event_type === "GOVERNANCE_REQUEST" &&
        event.catalog_id === "GLOBAL_REFERENCE" && event.decision === "COMPARISON" &&
        event.reason_code === "COMPARISON_REQUESTED") return;
    var expected = event.country_code === "PK" ? "DRAP_PK" : event.country_code === "US" ? "FDA_US" : "NONE";
    if (event.catalog_id !== expected) return "CATALOG_NOT_ALLOWED";
    if (expected === "NONE") {
        if (event.decision !== "DENY" || event.reason_code !== "UNSUPPORTED_COUNTRY") return "INVALID_DECISION";
    } else if (event.decision !== "ALLOW" ||
               event.reason_code !== (event.event_type === "GOVERNANCE_REQUEST" ? "POLICY_APPLIED" : "REFERENCE_ONLY")) {
        return "INVALID_DECISION";
    }
}
