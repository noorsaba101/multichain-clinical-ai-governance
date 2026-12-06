"""Set up and use the isolated MultiChain referral policy and audit streams."""

import argparse
import json
import os
from pathlib import Path

from .governance import GovernanceError, RPC, confirmed
from .referral import IDENTITIES, ROUTES, generate_keys, initial_policy
from .symptoms import ROOT


CHAIN = "ReferralGovernance"
RPC_PORT = 6490
RULES_STREAM = "referral_policies"
AUDIT_STREAM = "referral_audit"
POLICY_KEY = "referral-policy"
FILTER = "referral_metadata"
FILTER_FILE = ROOT / "blockchain/referral_filter.js"
KEY_FILE = ROOT / "results/referral-demo/identities.json"


def read_keys(create=False):
    if create:
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        try:
            with os.fdopen(os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                           encoding="utf-8") as handle:
                json.dump(generate_keys(), handle)
        except FileExistsError:
            pass
    try:
        return json.loads(KEY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GovernanceError("The local referral keyring is unavailable. Check the referral setup.") from exc


class MultiChainReferral:
    def __init__(self, rpc=None):
        self.rpc = rpc if rpc is not None else RPC(port=RPC_PORT, chain=CHAIN)

    def ready(self):
        streams = self.rpc.call("liststreams", AUDIT_STREAM, True)
        if not streams or not any(item["name"] == FILTER for item in streams[0].get("filters", [])):
            raise GovernanceError("The referral audit filter is not active. Run the referral setup first.")
        if self.rpc.call("getfiltercode", FILTER).strip() != FILTER_FILE.read_text(encoding="utf-8").strip():
            raise GovernanceError("The active referral audit filter differs from the repository.")

    def policy(self, *, check_pending=False):
        items = self.rpc.call("liststreamkeyitems", RULES_STREAM, POLICY_KEY, False, 100, -100)
        confirmed_versions = {}
        pending = []
        for item in items:
            if not item.get("valid", True):
                continue
            bundle = item["data"]["json"]
            self.validate_policy(bundle)
            if item.get("confirmations", 0) < 1:
                pending.append(bundle["version"])
                continue
            version = bundle["version"]
            if version in confirmed_versions:
                raise GovernanceError("Conflicting referral policy versions.")
            confirmed_versions[version] = (item["txid"], bundle)
        if not confirmed_versions:
            raise GovernanceError("No confirmed referral policy is available. Run the referral setup first.")
        latest = max(confirmed_versions)
        if check_pending and any(version >= latest for version in pending):
            raise GovernanceError("A referral policy update is still awaiting confirmation.")
        return confirmed_versions[latest]

    @staticmethod
    def validate_policy(bundle):
        if (bundle.get("schema_version") != 1 or type(bundle.get("version")) is not int or bundle["version"] < 1
                or bundle.get("routes") != ROUTES or set(bundle.get("agents", {})) != IDENTITIES.keys()):
            raise GovernanceError("Invalid referral policy.")
        for name, (role, provider) in IDENTITIES.items():
            entry = bundle["agents"][name]
            if (entry.get("role") != role or entry.get("provider") != provider
                    or type(entry.get("active")) is not bool):
                raise GovernanceError("Invalid referral agent registration.")
            try:
                valid_key = len(bytes.fromhex(entry["key"])) == 32
            except (KeyError, TypeError, ValueError):
                valid_key = False
            if not valid_key:
                raise GovernanceError("Invalid referral agent public key.")

    def audit(self, event):
        return self.rpc.call("publish", AUDIT_STREAM, event["event_id"], {"json": event})


def setup(ledger):
    rpc = ledger.rpc
    existing = {stream["name"] for stream in rpc.call("liststreams")}
    for stream in (RULES_STREAM, AUDIT_STREAM):
        if stream not in existing:
            rpc.call("create", "stream", stream, False)
        rpc.call("subscribe", stream)
    code = FILTER_FILE.read_text(encoding="utf-8")
    if not any(record["name"] == FILTER for record in rpc.call("liststreamfilters")):
        if not rpc.call("teststreamfilter", {}, code).get("compiled"):
            raise GovernanceError("The referral audit filter failed to compile.")
        rpc.call("create", "streamfilter", FILTER, {}, code)
    if rpc.call("getfiltercode", FILTER).strip() != code.strip():
        raise GovernanceError("The existing filter name refers to different code.")
    info = rpc.call("liststreams", AUDIT_STREAM, True)[0]
    if not any(item["name"] == FILTER for item in info.get("filters", [])):
        rpc.call("approvefrom", info["creators"][0], FILTER, {"for": AUDIT_STREAM, "approve": True})
    ledger.ready()
    if not rpc.call("liststreamkeyitems", RULES_STREAM, POLICY_KEY, False, 1):
        policy = initial_policy(read_keys(create=True))
        txid = rpc.call("publish", RULES_STREAM, POLICY_KEY, {"json": policy})
        confirmed(rpc, RULES_STREAM, txid)
    txid, bundle = ledger.policy()
    keys = read_keys()
    enrolled = initial_policy(keys)["agents"]
    if any(enrolled[name]["key"] != bundle["agents"][name]["key"] for name in IDENTITIES):
        raise GovernanceError("Local referral keys do not match the on-chain registrations.")
    return txid, bundle


def set_scheduler(ledger, active):
    ledger.ready()
    old_txid, bundle = ledger.policy(check_pending=True)
    if bundle["agents"]["scheduler"]["active"] == active:
        return old_txid, bundle
    bundle["agents"]["scheduler"]["active"] = active
    bundle["version"] += 1
    if ledger.policy(check_pending=True)[0] != old_txid:
        raise GovernanceError("The policy changed. Recheck the current scheduler status.")
    txid = ledger.rpc.call("publish", RULES_STREAM, POLICY_KEY, {"json": bundle})
    confirmed(ledger.rpc, RULES_STREAM, txid)
    return txid, bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "status", "revoke-scheduler", "restore-scheduler"))
    command = parser.parse_args().command
    try:
        ledger = MultiChainReferral()
        if command == "setup":
            txid, bundle = setup(ledger)
        elif command == "status":
            ledger.ready()
            txid, bundle = ledger.policy()
        else:
            txid, bundle = set_scheduler(ledger, command == "restore-scheduler")
    except GovernanceError as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"chain": CHAIN, "policy_txid": txid, "policy": bundle}, indent=2))


if __name__ == "__main__":
    main()
