"""Local MultiChain policy retrieval and stream audit client."""

import argparse
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from .drap import SNAPSHOT_FILE as DRAP_CATALOG_FILE
from .symptoms import ROOT


CHAIN = "ClinicalGovernance"
RULES_STREAM = "governance_rules"
EVENTS_STREAM = "governance_events"
FILTER = "clinical_audit_rules"
POLICY_KEY = "clinical-ai"
BASELINE_RULE_IDS = {"AUDIT-MINIMUM-DATA", "PK-MEDICINE-CATALOG"}
MANUFACTURER_RULE = "PK-MANUFACTURER"
EXCLUSION_FIELDS = {
    "PK-EXCLUDE-MANUFACTURER": "manufacturer_id",
    "PK-EXCLUDE-INGREDIENT": "drug",
    "PK-EXCLUDE-PRODUCT": "registration",
}
POLICY_RULE_IDS = BASELINE_RULE_IDS | {MANUFACTURER_RULE} | EXCLUSION_FIELDS.keys()
POLICY_FILE = ROOT / "policies/classroom_rules.json"
FILTER_FILE = ROOT / "blockchain/governance_filter.js"
CATALOG_FILE = ROOT / "config/catalogs.json"
SNAPSHOT = ROOT / "results/latest_governance.json"
POLICY_WRITE_LOCK = ROOT / "results/policy-write.lock"
REGIONAL_CATALOGS = {"PK": "DRAP_PK", "US": "FDA_US"}
AUDIT_FIELDS = {"schema_version", "event_type", "demo_run_id", "country_code",
                "catalog_id", "policy_txid", "decision", "reason_code"}


class GovernanceError(RuntimeError):
    pass


class RPC:
    def __init__(self, config=None, port=6488, *, chain=CHAIN):
        config = Path(config) if config else Path(os.environ["APPDATA"]) / "MultiChain" / chain / "multichain.conf"
        try:
            values = {}
            for line in config.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip() in {"rpcuser", "rpcpassword"}:
                    values[key.strip()] = value.strip()
            credentials = f"{values['rpcuser']}:{values['rpcpassword']}".encode()
        except (OSError, KeyError) as exc:
            raise GovernanceError("The dedicated node RPC configuration is missing or incomplete.") from None
        self.auth = "Basic " + base64.b64encode(credentials).decode("ascii")
        self.url = f"http://127.0.0.1:{port}"
        if self.call("getinfo").get("chainname") != chain:
            raise GovernanceError(f"The RPC port does not belong to the {chain} chain.")

    def call(self, method, *params):
        body = json.dumps({"method": method, "params": params, "id": "clinical-lab"}).encode()
        request = Request(self.url, body, {"Content-Type": "application/json", "Authorization": self.auth})
        try:
            with urlopen(request, timeout=12) as response:
                reply = json.load(response)
        except HTTPError as exc:
            try:
                reply = json.loads(exc.read())
            except (ValueError, OSError):
                raise GovernanceError(f"{method}: HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError):
            raise GovernanceError(f"{method}: cannot reach the dedicated MultiChain node.") from None
        if reply.get("error"):
            error = reply["error"]
            raise GovernanceError(f"{method}: {error.get('code')} {error.get('message')}")
        return reply["result"]


def ready_filter(rpc):
    records = rpc.call("liststreams", EVENTS_STREAM, True)
    if not records or not any(item.get("name") == FILTER for item in records[0].get("filters", [])):
        raise GovernanceError("The required stream filter is not active on governance_events.")
    if rpc.call("getfiltercode", FILTER).strip() != FILTER_FILE.read_text(encoding="utf-8").strip():
        raise GovernanceError("The active stream-filter code differs from the checked-in filter.")


def check_policy(bundle):
    if (bundle.get("schema_version") != 1 or bundle.get("bundle_id") != "CLINICAL-AI-GOVERNANCE"
            or type(bundle.get("version")) is not int or bundle["version"] < 1):
        raise GovernanceError("Invalid policy bundle identity or version.")
    rules = bundle.get("rules", [])
    by_id = {rule["rule_id"]: rule for rule in rules}
    if set(by_id) - POLICY_RULE_IDS or len(by_id) != len(rules):
        raise GovernanceError("Unsupported or duplicate policy rules.")
    audit = by_id.get("AUDIT-MINIMUM-DATA", {})
    pk = by_id.get("PK-MEDICINE-CATALOG", {})
    if (audit.get("check", {}).get("type") != "allow_fields_only"
            or set(audit["check"].get("allowed_fields", [])) != AUDIT_FIELDS
            or pk.get("check", {}).get("type") != "require_field_value"
            or pk["check"].get("field") != "catalog_id"
            or pk["check"].get("equals") != "DRAP_PK"):
        raise GovernanceError("Published policy conflicts with the installed stream filter.")
    manufacturer = by_id.get("PK-MANUFACTURER")
    if manufacturer:
        check = manufacturer.get("check", {})
        value = check.get("equals")
        if check.get("type") != "require_field_value" or check.get("field") != "manufacturer_id" or not (
            isinstance(value, str) and re.fullmatch(r"[A-Z0-9_]{1,24}", value)
        ):
            raise GovernanceError("Invalid manufacturer restriction.")
    for rule_id in EXCLUSION_FIELDS.keys() & by_id.keys():
        check_exclusion_rule(by_id[rule_id])
    return by_id


def check_exclusion_rule(rule):
    field = EXCLUSION_FIELDS[rule["rule_id"]]
    check = rule.get("check")
    values = check.get("values") if isinstance(check, dict) else None
    pattern = {"manufacturer_id": r"[A-Z0-9_]{1,24}", "registration": r"[0-9]{1,20}",
               "drug": r"[a-z0-9][a-z0-9 +()/.,-]{0,119}"}[field]
    if (set(rule) - {"rule_id", "version", "sources", "applies_to", "check"}
            or rule.get("applies_to") != {"catalog_id": "DRAP_PK"}
            or not isinstance(check, dict)
            or set(check) != {"type", "field", "values"}
            or check["type"] != "exclude_field_values"
            or check["field"] != field
            or not isinstance(values, list)
            or not 1 <= len(values) <= 100
            or not all(isinstance(value, str) and re.fullmatch(pattern, value) for value in values)
            or len(set(values)) != len(values)):
        raise GovernanceError(f"{rule['rule_id']} must exclude a list of unique {field} values in DRAP_PK.")
    return values


def latest_policy(rpc, *, require_no_pending=False):
    # Governance rule updates are append-only; wait for a block before accepting a new version.
    items = rpc.call("liststreamkeyitems", RULES_STREAM, POLICY_KEY, False, 100)
    versions = {}
    pending_versions = []
    for item in items:
        if not item.get("valid", True):
            continue
        is_confirmed = item.get("confirmations", 0) > 0
        if not is_confirmed and not require_no_pending:
            continue
        bundle = item.get("data", {}).get("json", {})
        if not isinstance(bundle, dict) or bundle.get("status") != "active":
            continue
        if not is_confirmed:
            if type(bundle.get("version")) is int:
                pending_versions.append(bundle["version"])
            continue
        check_policy(bundle)
        version = bundle["version"]
        if version in versions:
            raise GovernanceError(f"Conflicting confirmed policy version {version}.")
        versions[version] = (item["txid"], bundle)
    if not versions:
        raise GovernanceError("No confirmed active rules. Run governance setup first.")
    latest = max(versions)
    if any(version >= latest for version in pending_versions):
        raise GovernanceError("A policy update is awaiting confirmation. Check MultiChain streams before drafting again.")
    return versions[latest]


def confirmed(rpc, stream, txid, seconds=45):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        item = rpc.call("getstreamitem", stream, txid)
        if item.get("confirmations", 0) >= 1:
            return
        time.sleep(1)
    raise GovernanceError(f"Transaction {txid} was sent but is still awaiting confirmation. Check it before retrying.")


def _publish_policy_item(rpc, bundle):
    check_policy(bundle)
    return rpc.call("publish", RULES_STREAM, POLICY_KEY, {"json": {**bundle, "status": "active"}})


@contextmanager
def policy_write_lock():
    # The OS releases this lock when the file handle closes, even if the app exits.
    POLICY_WRITE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with POLICY_WRITE_LOCK.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise GovernanceError("Another local policy update is in progress. Check the policy before trying again.") from None
        yield


def submit_policy_update(rpc, bundle, *, expected_txid):
    with policy_write_lock():
        current_txid, active = latest_policy(rpc, require_no_pending=True)
        if current_txid != expected_txid:
            raise GovernanceError("The confirmed policy changed after the preview. Preview the rule again.")
        check_policy(bundle)
        if bundle["version"] <= active["version"]:
            raise GovernanceError("The new policy version must exceed the confirmed active version.")
        return _publish_policy_item(rpc, bundle)


def publish_bundle(rpc, bundle, *, expected_txid=None):
    if expected_txid is None:
        txid = _publish_policy_item(rpc, bundle)
    else:
        txid = submit_policy_update(rpc, bundle, expected_txid=expected_txid)
    confirmed(rpc, RULES_STREAM, txid)
    return txid


def setup(rpc):
    existing = {record["name"] for record in rpc.call("liststreams")}
    for stream in (RULES_STREAM, EVENTS_STREAM):
        if stream not in existing:
            rpc.call("create", "stream", stream, False)
        rpc.call("subscribe", stream)
    code = FILTER_FILE.read_text(encoding="utf-8")
    if not any(record.get("name") == FILTER for record in rpc.call("liststreamfilters")):
        compiled = rpc.call("teststreamfilter", {}, code)
        if not compiled.get("compiled"):
            raise GovernanceError(f"Filter compilation failed: {compiled}")
        rpc.call("create", "streamfilter", FILTER, {}, code)
    if rpc.call("getfiltercode", FILTER).strip() != code.strip():
        raise GovernanceError("Existing filter name points to different code.")
    info = rpc.call("liststreams", EVENTS_STREAM, True)[0]
    if not any(item.get("name") == FILTER for item in info.get("filters", [])):
        rpc.call("approvefrom", info["creators"][0], FILTER, {"for": EVENTS_STREAM, "approve": True})
    ready_filter(rpc)
    if not rpc.call("liststreamkeyitems", RULES_STREAM, POLICY_KEY, False, 1):
        publish_bundle(rpc, json.loads(POLICY_FILE.read_text(encoding="utf-8")))
    txid, bundle = latest_policy(rpc)
    return {"chain": CHAIN, "rules_stream": RULES_STREAM, "event_stream": EVENTS_STREAM,
            "filter": FILTER, "policy_txid": txid, "version": bundle["version"]}


def route(country, comparison):
    if comparison:
        return "GLOBAL_REFERENCE", "COMPARISON"
    if country in REGIONAL_CATALOGS:
        return REGIONAL_CATALOGS[country], "ALLOW"
    return "NONE", "DENY"


def event_record(run_id, country, catalog, txid, decision, initial=False):
    if initial:
        event_type = "GOVERNANCE_REQUEST"
        reason = {"COMPARISON": "COMPARISON_REQUESTED", "ALLOW": "POLICY_APPLIED",
                  "DENY": "UNSUPPORTED_COUNTRY"}[decision]
    else:
        event_type = "CATALOG_COMPARISON" if decision == "COMPARISON" else "CATALOG_LOOKUP"
        reason = "UNSUPPORTED_COUNTRY" if decision == "DENY" else "REFERENCE_ONLY"
    return {"schema_version": 1, "event_type": event_type, "demo_run_id": run_id,
            "country_code": country, "catalog_id": catalog, "policy_txid": txid,
            "decision": decision, "reason_code": reason}


def publish_event(rpc, event):
    return rpc.call("publish", EVENTS_STREAM, [event["demo_run_id"], event["event_type"]], {"json": event})


def snapshot(txid, bundle):
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"policy_txid": txid, "bundle": bundle}
    fd = SNAPSHOT.with_name("latest_governance-" + uuid.uuid4().hex + ".tmp")
    try:
        fd.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        fd.replace(SNAPSHOT)
    finally:
        fd.unlink(missing_ok=True)


def load_catalog(catalog_id):
    catalogs = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    catalog = catalogs.get(catalog_id, {"label": "No configured regional reference catalog", "items": []})
    if catalog_id != "DRAP_PK":
        return catalog
    snapshot = json.loads(DRAP_CATALOG_FILE.read_text(encoding="utf-8"))
    return {**catalog, "items": snapshot["items"], "retrieved_on": snapshot["retrieved_on"],
            "source": snapshot["source"], "source_pages": snapshot["source_pages"]}


def catalog_reference(catalog_id, label, bundle):
    catalog = load_catalog(catalog_id)
    rules = check_policy(bundle)
    result = {"catalog_id": catalog_id, "label": catalog["label"]}
    if catalog_id != "DRAP_PK":
        return {**result, "reference_items": list(catalog["items"]) if label == "influenza" else []}

    indications = catalog["indications"].get(label, {})
    by_registration = indications.get("registrations", {})
    by_ingredient = indications.get("ingredients", {})
    matches = []
    for item in catalog["items"]:
        product_evidence = by_registration.get(item["registration"])
        evidence = product_evidence or by_ingredient.get(item["drug"])
        if evidence:
            matches.append({**item, "evidence_url": evidence["source"], "evidence_authority": evidence["authority"],
                            "evidence_type": "Product indication" if product_evidence else "Ingredient-level reference"})

    restriction = rules.get(MANUFACTURER_RULE)
    items = matches
    if restriction:
        items = [item for item in items if item["manufacturer_id"] == restriction["check"]["equals"]]
    exclusions = [(field, set(rules[rule_id]["check"]["values"]))
                  for rule_id, field in EXCLUSION_FIELDS.items() if rule_id in rules]
    items = [item for item in items if all(item[field] not in values for field, values in exclusions)]
    return {**result, "reference_items": items,
            "snapshot": {"retrieved_on": catalog["retrieved_on"], "source": catalog["source"],
                         "pages": len(catalog["source_pages"])},
            "counts": {"stored": len(catalog["items"]), "indication_matches": len(matches), "after_policy": len(items)}}


def manufacturer_policy(active, manufacturer):
    manufacturers = {entry["manufacturer_id"] for entry in load_catalog("DRAP_PK")["items"]}
    if manufacturer != "ANY" and manufacturer not in manufacturers:
        choices = ", ".join(sorted(manufacturers))
        raise GovernanceError(f"Choose one of these manufacturers or ANY: {choices}.")
    rules = [rule for rule in active["rules"] if rule["rule_id"] != "PK-MANUFACTURER"]
    if manufacturer != "ANY":
        rules.append({
            "rule_id": "PK-MANUFACTURER", "version": active["version"] + 1,
            "sources": [{"authority": "Classroom policy publisher", "provision": "Manufacturer demo"}],
            "applies_to": {"catalog_id": "DRAP_PK"},
            "check": {"type": "require_field_value", "field": "manufacturer_id", "equals": manufacturer},
        })
    return {**active, "version": active["version"] + 1, "rules": rules}


def filter_checks(rpc):
    ready_filter(rpc)
    policy, _ = latest_policy(rpc)
    valid = event_record(uuid.uuid4().hex, "PK", "DRAP_PK", policy, "ALLOW")
    cases = {
        "valid": (valid, None),
        "wrong_catalog": ({**valid, "catalog_id": "GLOBAL_REFERENCE"}, "CATALOG_NOT_ALLOWED"),
        "missing_country": ({k: v for k, v in valid.items() if k != "country_code"}, "MISSING_REQUIRED_FIELD"),
        "unapproved_field": ({**valid, "prompt": "synthetic test"}, "UNAPPROVED_AUDIT_FIELD"),
    }
    results = {}
    for name, (record, expected) in cases.items():
        try:
            txid = publish_event(rpc, record)
        except GovernanceError as exc:
            if expected is None or expected not in str(exc):
                raise
            results[name] = {"rejected_with": expected}
        else:
            if expected is not None:
                raise GovernanceError(f"Filter incorrectly accepted {name}: {txid}")
            results[name] = {"accepted_txid": txid}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "status", "test-filter", "publish-rules", "set-manufacturer"))
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--manufacturer")
    args = parser.parse_args()
    rpc = RPC()
    if args.command == "setup":
        result = setup(rpc)
    elif args.command == "test-filter":
        result = filter_checks(rpc)
    else:
        ready_filter(rpc)
        txid, active = latest_policy(rpc)
        result = {"chain": CHAIN, "policy_txid": txid, "bundle": active}
        if args.command == "publish-rules":
            if not args.rules:
                parser.error("publish-rules requires --rules")
            bundle = json.loads(args.rules.read_text(encoding="utf-8"))
            result = {"policy_txid": publish_bundle(rpc, bundle, expected_txid=txid), "version": bundle["version"]}
        if args.command == "set-manufacturer":
            if not args.manufacturer:
                parser.error("set-manufacturer requires --manufacturer")
            bundle = manufacturer_policy(active, args.manufacturer.upper())
            result = {"policy_txid": publish_bundle(rpc, bundle, expected_txid=txid), "version": bundle["version"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
