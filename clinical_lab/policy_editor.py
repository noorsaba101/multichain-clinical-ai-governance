"""Draft supported Pakistan manufacturer updates from rule text or JSON."""

import json
import re

from . import governance as grc


RESTRICT_EXAMPLE = "For Pakistan, only show products from Arsons."
CLEAR_EXAMPLE = "For Pakistan, allow all catalog manufacturers."
MAX_RULE_TEXT = 240
MAX_RULE_JSON = 16_000
MANUFACTURER_RULE = "PK-MANUFACTURER"


def _name_key(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def parse_manufacturer_rule(text):
    if len(text) > MAX_RULE_TEXT:
        raise grc.GovernanceError(f"Use up to {MAX_RULE_TEXT} characters for the rule.")
    sentence = " ".join(text.split()).removesuffix(".").strip()
    if sentence.lower() == CLEAR_EXAMPLE.removesuffix(".").lower():
        return "ANY"
    match = re.fullmatch(r"for pakistan,? only show products from ([\w &().,-]+)", sentence, re.IGNORECASE)
    if match is None:
        raise grc.GovernanceError("This editor supports Pakistan manufacturer changes only. "
                                  "A new rule type needs a coded check before publication. "
                                  f'Try "{RESTRICT_EXAMPLE}"')

    data = json.loads(grc.CATALOG_FILE.read_text(encoding="utf-8"))
    name = _name_key(match[1])
    manufacturers = {item["manufacturer_id"] for item in data["DRAP_PK"]["items"]
                     if name in {_name_key(item["manufacturer_id"]), _name_key(item["manufacturer"])}}
    if len(manufacturers) != 1:
        raise grc.GovernanceError("Use one manufacturer name or ID from the Pakistan catalog.")
    return manufacturers.pop()


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise grc.GovernanceError(f"JSON field {key!r} occurs more than once.")
        fields[key] = value
    return fields


def _parse_rule_json(text):
    if len(text) > MAX_RULE_JSON:
        raise grc.GovernanceError(f"Use up to {MAX_RULE_JSON:,} characters of policy JSON.")
    try:
        document = json.loads(text.lstrip("\ufeff"), object_pairs_hook=_unique_fields)
    except json.JSONDecodeError as exc:
        raise grc.GovernanceError(f"Invalid JSON on line {exc.lineno}, column {exc.colno}: {exc.msg}.") from None
    except RecursionError:
        raise grc.GovernanceError("The policy JSON is nested too deeply.") from None
    if not isinstance(document, dict):
        raise grc.GovernanceError("Paste a JSON object for one rule or a complete policy bundle.")
    rules = document.get("rules", [document])
    if not isinstance(rules, list):
        raise grc.GovernanceError("The policy rules field must be a JSON array.")

    by_id = {}
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("rule_id"), str):
            raise grc.GovernanceError("Each rule needs a string rule_id.")
        rule_id = rule["rule_id"]
        if rule_id not in grc.POLICY_RULE_IDS:
            raise grc.GovernanceError(f"Rule {rule_id!r} needs a coded check and tests before it can be published.")
        if rule_id in by_id:
            raise grc.GovernanceError(f"Rule {rule_id!r} occurs more than once.")
        by_id[rule_id] = rule
    return document, by_id


def _manufacturer_from_json(document, rules, active, active_rules):
    if "rules" in document:
        if type(document.get("version")) is not int or document["version"] < 1:
            raise grc.GovernanceError("A complete policy bundle needs a positive integer version.")
        if document.get("status", "active") != "active":
            raise grc.GovernanceError("Use an active policy bundle as the restore source.")
        pakistan_scope = rules.get("PK-MEDICINE-CATALOG", {}).get("applies_to")
        if isinstance(pakistan_scope, dict) and pakistan_scope.get("country_code", "PK") != "PK":
            raise grc.GovernanceError("PK-MEDICINE-CATALOG applies to PK. To run a US case, choose US in Run case → Country. "
                                      "Changing the country mapping requires changes to Python routing and the Stream Filter.")
        editable = {"rules", "version", "status"}
        submitted_metadata = {key: value for key, value in document.items() if key not in editable}
        active_metadata = {key: value for key, value in active.items() if key not in editable}
        submitted_base = {key: value for key, value in rules.items() if key != MANUFACTURER_RULE}
        active_base = {key: value for key, value in active_rules.items() if key != MANUFACTURER_RULE}
        if submitted_metadata != active_metadata or submitted_base != active_base:
            raise grc.GovernanceError("A restore must retain the current baseline rules and policy metadata. "
                                      "Changes to those rules need a coded check and tests.")
    elif MANUFACTURER_RULE not in rules:
        raise grc.GovernanceError("Use PK-MANUFACTURER to add or replace a rule. "
                                  "The baseline rules are fixed by the current enforcement code.")

    rule = rules.get(MANUFACTURER_RULE)
    if rule is None:
        return "ANY"
    check = rule.get("check")
    if (set(rule) - {"rule_id", "version", "sources", "applies_to", "check"}
            or rule.get("applies_to") != {"catalog_id": "DRAP_PK"}
            or not isinstance(check, dict)
            or set(check) != {"type", "field", "equals"}
            or check["type"] != "require_field_value"
            or check["field"] != "manufacturer_id"):
        raise grc.GovernanceError("PK-MANUFACTURER must require manufacturer_id for DRAP_PK. "
                                  "Other checks or scope changes need a coded check and tests.")
    manufacturer = check["equals"]
    if not isinstance(manufacturer, str) or not re.fullmatch(r"[A-Z0-9_]{1,24}", manufacturer) or manufacturer == "ANY":
        raise grc.GovernanceError("Set check.equals to one manufacturer ID from the Pakistan catalog, such as ARSONS.")
    return manufacturer


def draft_manufacturer_rule(rpc, text, *, input_format="text"):
    if input_format == "text":
        manufacturer = parse_manufacturer_rule(text)
    elif input_format == "json":
        document, submitted_rules = _parse_rule_json(text)
    else:
        raise ValueError("Choose rule text or JSON.")

    grc.ready_filter(rpc)
    txid, active = grc.latest_policy(rpc, require_no_pending=True)
    active_rules = grc.check_policy(active)
    if input_format == "json":
        manufacturer = _manufacturer_from_json(document, submitted_rules, active, active_rules)
    old_rule = active_rules.get(MANUFACTURER_RULE)
    previous = old_rule["check"]["equals"] if old_rule else "ANY"
    if previous == manufacturer:
        raise grc.GovernanceError("The confirmed policy already has this manufacturer setting.")
    bundle = grc.manufacturer_policy(active, manufacturer)
    grc.check_policy(bundle)
    draft = {"text": text, "input_format": input_format, "base_txid": txid, "base_version": active["version"],
             "previous": previous, "manufacturer": manufacturer, "bundle": bundle}
    if input_format == "json" and "rules" in document:
        draft["restore_version"] = document["version"]
    return draft
