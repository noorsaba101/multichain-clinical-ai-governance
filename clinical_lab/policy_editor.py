"""Draft supported Pakistan catalog policies for human review."""

import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import governance as grc


RESTRICT_EXAMPLE = "For Pakistan, include only manufacturer Arsons."
CLEAR_EXAMPLE = "For Pakistan, allow all catalog manufacturers."
MAX_RULE_TEXT = 240
MAX_RULE_JSON = 16_000
MANUFACTURER_RULE = grc.MANUFACTURER_RULE
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
TEMPORARY_SCOPE_MESSAGE = (
    "Temporary and case-only rules are unsupported. "
    "Enter a standing rule that also applies to future Pakistan catalog lookups."
)
TEMPORARY_SCOPE = re.compile(
    r"\b(?:temporar(?:y|ily)|one[- ](?:off|time)|case[- ]specific|single[- ](?:case|run|use)|"
    r"for (?:now|the time being|today|tonight|tomorrow|"
    r"(?:this|(?:the )?(?:current|next)|one|a single) (?:case|run|visit|lookup|request|session|time))|"
    r"(?:this (?:case|run|session|time)|today|tonight|tomorrow) only|"
    r"(?:just|only) (?:this (?:case|run|session|time|once)|once|today|tonight|tomorrow)|"
    r"(?:for (?:the next )?|expires? (?:after|in) )"
    r"(?:\d+(?:\.\d+)?|an?|one|two|three|four|five|six|seven|eight|nine|ten|a few|several) "
    r"(?:minutes?|hours?|days?|weeks?|months?|years?|cases?|runs?|visits?)|"
    r"(?:until|through|expires? (?:at|on)) "
    r"(?:today|tonight|tomorrow|midnight|noon|(?:the end of )?(?:this |next )?"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|year)|"
    r"\d{1,2}:\d{2}|\d{1,4}[-/]\d{1,2}(?:[-/]\d{1,4})?))\b",
    re.IGNORECASE,
)
EXCLUSION_EXAMPLES = (
    "For Pakistan, exclude manufacturer Arsons.",
    "For Pakistan, exclude active ingredient oseltamivir.",
    "For Pakistan, exclude registration number 106262.",
)
CLEAR_EXCLUSIONS = "For Pakistan, clear all exclusions."
EXCLUSION_ACTIONS = {
    "exclude_manufacturer": "PK-EXCLUDE-MANUFACTURER",
    "exclude_ingredient": "PK-EXCLUDE-INGREDIENT",
    "exclude_product": "PK-EXCLUDE-PRODUCT",
}
SETTING_NAMES = {
    MANUFACTURER_RULE: "Only allow manufacturer",
    "PK-EXCLUDE-MANUFACTURER": "Excluded manufacturers",
    "PK-EXCLUDE-INGREDIENT": "Excluded active ingredients",
    "PK-EXCLUDE-PRODUCT": "Excluded registration numbers",
}


class UnrecognizedRuleText(grc.GovernanceError):
    """The built-in parser did not recognize the text as a supported command."""


class UnchangedPolicy(grc.GovernanceError):
    def __init__(self, txid, bundle, message):
        super().__init__(message)
        self.txid = txid
        self.bundle = bundle


def _name_key(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def parse_manufacturer_rule(text):
    if len(text) > MAX_RULE_TEXT:
        raise grc.GovernanceError(f"Use up to {MAX_RULE_TEXT} characters for the rule.")
    sentence = " ".join(text.split()).removesuffix(".").strip()
    if sentence.lower() == CLEAR_EXAMPLE.removesuffix(".").lower():
        return "ANY"
    match = re.fullmatch(
        r"for pakistan,? (?:only show products from |include only manufacturer )([\w &().,-]+)",
        sentence, re.IGNORECASE,
    )
    if match is None:
        raise UnrecognizedRuleText("Use a supported Pakistan catalog rule. "
                                  "A new rule type needs a coded check before publication. "
                                  f'Try "{RESTRICT_EXAMPLE}"')

    return catalog_target("manufacturer_id", match[1])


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


def _check_restore(document, rules, active, active_rules):
    if type(document.get("version")) is not int or document["version"] < 1:
        raise grc.GovernanceError("A complete policy bundle needs a positive integer version.")
    if document.get("status", "active") != "active":
        raise grc.GovernanceError("Use an active policy bundle as the restore source.")
    pakistan_scope = rules.get("PK-MEDICINE-CATALOG", {}).get("applies_to")
    if isinstance(pakistan_scope, dict) and pakistan_scope.get("country_code", "PK") != "PK":
        raise grc.GovernanceError("PK-MEDICINE-CATALOG applies to PK. To run a US case, choose US in Run case → Country. "
                                  "Changing the country mapping requires changes to Python routing and the Stream Filter.")
    editable = {"rules", "version", "status"}
    if ({key: value for key, value in document.items() if key not in editable} !=
            {key: value for key, value in active.items() if key not in editable}
            or any(rules.get(key) != active_rules.get(key) for key in grc.BASELINE_RULE_IDS)):
        raise grc.GovernanceError("A restore must retain the current baseline rules and policy metadata. "
                                  "Changes to those rules need a coded check and tests.")


def _manufacturer_from_rule(rule):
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


def catalog_target(field, target):
    items = grc.load_catalog("DRAP_PK")["items"]
    if field == "manufacturer_id":
        matches = {item[field] for item in items
                   if _name_key(target) in {_name_key(item[field]), _name_key(item["manufacturer"])}}
        description = "manufacturer name or ID"
    elif field == "drug":
        matches = {item[field].casefold() for item in items if item[field] and item[field].casefold() == target.casefold().strip()}
        description = "active ingredient"
    else:
        matches = {item[field] for item in items if item.get(field) == target.strip()}
        description = "registration number"
    if len(matches) != 1:
        raise grc.GovernanceError(f"Use one {description} from the Pakistan catalog.")
    return matches.pop()


def _parse_text(text):
    sentence = " ".join(text.split()).removesuffix(".")
    if sentence.casefold() == CLEAR_EXCLUSIONS.removesuffix(".").casefold():
        return "clear_exclusions", ""
    forms = {
        "exclude_manufacturer": r"(?:exclude|ban) (?:manufacturer |(?:all )?(?:products|medicines) from )",
        "exclude_ingredient": r"(?:exclude|ban) (?:active )?ingredient ",
        "exclude_product": r"(?:exclude|ban) (?:product with )?registration(?: number)? ",
    }
    for action, prefix in forms.items():
        match = re.fullmatch(r"for pakistan,? " + prefix + r"([\w &().,+/-]+)", sentence, re.IGNORECASE)
        if match:
            return action, match[1].strip()
    manufacturer = parse_manufacturer_rule(text)
    if manufacturer == "ANY":
        return "clear_manufacturer", ""
    return "allow_manufacturer", manufacturer


def validate_rule_text(text):
    if len(text) > MAX_RULE_TEXT:
        raise grc.GovernanceError(f"Use up to {MAX_RULE_TEXT} characters for the rule.")
    if not text.strip():
        raise grc.GovernanceError("Enter a rule to preview.")
    if TEMPORARY_SCOPE.search(" ".join(text.split())):
        raise grc.GovernanceError(TEMPORARY_SCOPE_MESSAGE)


def _ollama_draft(text, model):
    actions = [*EXCLUSION_ACTIONS, "allow_manufacturer", "clear_manufacturer", "clear_exclusions",
               "temporary_scope", "unsupported"]
    schema = {
        "type": "object", "required": ["action", "value"], "additionalProperties": False,
        "properties": {"action": {"enum": actions}, "value": {"type": "string"}},
    }
    instructions = (
        "Translate one classroom policy request for the Pakistan DRAP catalog into JSON. "
        "Use exclude_manufacturer to ban products from one company; exclude_ingredient to ban one active ingredient; "
        "exclude_product to ban one product by its explicitly stated registration number; "
        "allow_manufacturer to allow only one manufacturer; clear_manufacturer to allow all manufacturers; "
        "or clear_exclusions to remove all exclusions. A request to exclude a named manufacturer is "
        "exclude_manufacturer. Use clear_exclusions only when the user explicitly asks to remove all exclusions. "
        "Set value to the exact named target, or an empty string for clear actions. Pakistan is the catalog country. "
        "The editor supports standing catalog rules. For a request limited to a case, run, patient, session "
        "or period of time, return temporary_scope with an empty value. "
        "If the action, target or country is ambiguous or unsupported, return unsupported. "
        "Do not guess IDs. If multiple changes are requested return unsupported."
    )
    examples = (
        (RESTRICT_EXAMPLE, "allow_manufacturer", "Arsons"),
        (EXCLUSION_EXAMPLES[0], "exclude_manufacturer", "Arsons"),
        ("Leave medicines made by Hilton out of the Pakistan results.", "exclude_manufacturer", "Hilton"),
        (CLEAR_EXCLUSIONS, "clear_exclusions", ""),
        ("Leave Arsons out of the Pakistan results while I review this visit.", "temporary_scope", ""),
    )
    messages = [{"role": "system", "content": instructions}]
    for example, action, value in examples:
        messages.extend((
            {"role": "user", "content": example},
            {"role": "assistant", "content": json.dumps({"action": action, "value": value})},
        ))
    messages.append({"role": "user", "content": text})
    payload = {"model": model, "stream": False, "format": schema, "options": {"temperature": 0, "num_predict": 160},
               "messages": messages}
    request = Request("http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=40) as response:
            content = json.load(response)["message"]["content"]
        draft = json.loads(content, object_pairs_hook=_unique_fields)
    except HTTPError as exc:
        raise grc.GovernanceError(f"Ollama could not draft with {model} (HTTP {exc.code}). "
                                  "Check that the model is installed in Ollama or choose Built-in parser under Preview method.") from None
    except (URLError, OSError):
        raise grc.GovernanceError("Ollama is unavailable. Start the local service or use the built-in parser.") from None
    except (ValueError, KeyError, TypeError, RecursionError):
        raise grc.GovernanceError("Ollama did not return a valid rule draft.") from None
    if (not isinstance(draft, dict) or set(draft) != {"action", "value"}
            or draft["action"] not in actions or not isinstance(draft["value"], str)
            or len(draft["value"]) > MAX_RULE_TEXT):
        raise grc.GovernanceError("Ollama did not return a supported rule draft.")
    if draft["action"] == "temporary_scope":
        raise grc.GovernanceError(TEMPORARY_SCOPE_MESSAGE)
    if draft["action"] == "unsupported":
        raise grc.GovernanceError("This request needs a supported rule type and a clear target. "
                                  "A new type needs a coded check before publication.")
    return draft["action"], draft["value"].strip()


def _resolve_intent(action, value):
    if action in EXCLUSION_ACTIONS:
        return action, catalog_target(grc.EXCLUSION_FIELDS[EXCLUSION_ACTIONS[action]], value)
    if action == "allow_manufacturer":
        return action, catalog_target("manufacturer_id", value)
    return action, ""


def _describe_intent(action, value):
    label = {
        "allow_manufacturer": "Allow only manufacturer",
        "exclude_manufacturer": "Exclude manufacturer",
        "exclude_ingredient": "Exclude active ingredient",
        "exclude_product": "Exclude registration number",
        "clear_manufacturer": "Clear the manufacturer restriction",
        "clear_exclusions": "Clear all exclusions",
    }[action]
    return f"{label} {value}" if value else label


def _draft_text_intent(text, ollama_model):
    if not ollama_model:
        return _resolve_intent(*_parse_text(text)), None

    proposed = _ollama_draft(text, ollama_model)
    try:
        expected = _resolve_intent(*_parse_text(text))
    except grc.GovernanceError:
        # Free-form wording can still produce a supported, validated target.
        return _resolve_intent(*proposed), None

    try:
        resolved = _resolve_intent(*proposed)
    except grc.GovernanceError as exc:
        return expected, f"Ollama's draft did not pass validation. {exc} The preview uses the built-in parser."
    if resolved == expected:
        return resolved, None

    return expected, (
        f"Ollama proposed “{_describe_intent(*resolved)}.” "
        f"The preview uses the built-in interpretation “{_describe_intent(*expected)}.”"
    )


def _replace_exclusion(bundle, rule_id, values):
    rules = [rule for rule in bundle["rules"] if rule["rule_id"] != rule_id]
    rules.append({
        "rule_id": rule_id, "version": bundle["version"],
        "applies_to": {"catalog_id": "DRAP_PK"},
        "check": {"type": "exclude_field_values", "field": grc.EXCLUSION_FIELDS[rule_id], "values": sorted(set(values))},
    })
    return {**bundle, "rules": rules}


def _settings(rules):
    allowed = rules.get(MANUFACTURER_RULE, {}).get("check", {}).get("equals", "ANY")
    return {MANUFACTURER_RULE: (allowed,),
            **{key: tuple(sorted(rules[key]["check"]["values"])) if key in rules else ()
               for key in grc.EXCLUSION_FIELDS}}


def confirmed_catalog_settings(bundle):
    settings = _settings(grc.check_policy(bundle))
    if settings[MANUFACTURER_RULE] == ("ANY",):
        settings[MANUFACTURER_RULE] = ("Any manufacturer",)
    return [{"Setting": label, "Current": ", ".join(settings[key]) or "None"}
            for key, label in SETTING_NAMES.items()]


def draft_policy_rule(rpc, text, *, input_format="text", ollama_model=None):
    interpretation = None
    draft_note = None
    if input_format == "text":
        validate_rule_text(text)
        (action, value), draft_note = _draft_text_intent(text, ollama_model)
        interpretation = _describe_intent(action, value)
    elif input_format == "json":
        document, submitted = _parse_rule_json(text)
    else:
        raise ValueError("Choose rule text or JSON.")

    grc.ready_filter(rpc)
    txid, active = grc.latest_policy(rpc, require_no_pending=True)
    active_rules = grc.check_policy(active)
    bundle = {**active, "version": active["version"] + 1}
    if input_format == "json" and "rules" in document:
        _check_restore(document, submitted, active, active_rules)
        if MANUFACTURER_RULE in submitted:
            _manufacturer_from_rule(submitted[MANUFACTURER_RULE])
        bundle["rules"] = list(submitted.values())
    elif input_format == "json":
        rule_id = document["rule_id"]
        if rule_id == MANUFACTURER_RULE:
            bundle = grc.manufacturer_policy(active, _manufacturer_from_rule(document))
        elif rule_id in grc.EXCLUSION_FIELDS:
            field = grc.EXCLUSION_FIELDS[rule_id]
            values = [catalog_target(field, value) for value in grc.check_exclusion_rule(document)]
            bundle = _replace_exclusion(bundle, rule_id, values)
        else:
            raise grc.GovernanceError("The baseline rules are fixed by the current enforcement code.")
    elif action == "clear_exclusions":
        bundle["rules"] = [rule for rule in active["rules"] if rule["rule_id"] not in grc.EXCLUSION_FIELDS]
    elif action in EXCLUSION_ACTIONS:
        rule_id = EXCLUSION_ACTIONS[action]
        previous = active_rules.get(rule_id, {}).get("check", {}).get("values", [])
        bundle = _replace_exclusion(bundle, rule_id, [*previous, value])
    else:
        manufacturer = "ANY" if action == "clear_manufacturer" else value
        bundle = grc.manufacturer_policy(active, manufacturer)

    before = _settings(active_rules)
    after = _settings(grc.check_policy(bundle))
    changes = [{"Setting": label, "Current": ", ".join(before[key]) or "None", "Proposed": ", ".join(after[key]) or "None"}
               for key, label in SETTING_NAMES.items() if before[key] != after[key]]
    if not changes:
        message = f"Confirmed policy v{active['version']} already matches the proposed settings."
        if interpretation:
            message += f" The draft was “{interpretation}.”"
        if draft_note:
            message = f"{draft_note} {message}"
        raise UnchangedPolicy(txid, active, message)
    draft = {"text": text, "input_format": input_format, "ollama_model": ollama_model, "base_txid": txid,
             "base_version": active["version"], "base_policy": active, "changes": changes, "bundle": bundle,
             "interpretation": interpretation, "draft_note": draft_note,
             "previous": before[MANUFACTURER_RULE][0], "manufacturer": after[MANUFACTURER_RULE][0],
             "products_before": len(grc.catalog_reference("DRAP_PK", "influenza", active)["reference_items"]),
             "products_after": len(grc.catalog_reference("DRAP_PK", "influenza", bundle)["reference_items"])}
    if input_format == "json" and "rules" in document:
        draft["restore_version"] = document["version"]
    return draft


# Preserve the existing programmatic entry point for manufacturer drafts.
draft_manufacturer_rule = draft_policy_rule
