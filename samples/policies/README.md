# Policy editor samples

In **Policy editor**, paste a text sample into **Rule text**. In **Rule JSON**, paste a sample or use **Upload policy JSON** to fill the editable JSON box. Click **Apply master** to load the saved version 3 JSON. Preview the rule before approving publication.

| Sample | What to expect |
|---|---|
| Add Arsons as [text](add_arsons_manufacturer.txt) or [JSON](add_arsons_manufacturer.json) | Add `PK-MANUFACTURER` with `check.equals = ARSONS`. |
| [Change to Hilton](change_to_hilton_manufacturer.json) | Replace the active Arsons restriction with `HILTON`. |
| [Clear the restriction as text](clear_manufacturer_restriction.txt) | Remove `PK-MANUFACTURER` and allow all catalog manufacturers. |
| Unsupported eligibility rule as [text](unsupported_require_eligibility.txt) or [JSON](unsupported_require_eligibility.json) | Explain that it needs a coded check. **Approve and publish** stays disabled. |
| [Version 3 master bundle](master_v3.json) | Restore the unrestricted manufacturer setting with both baseline rules retained. |

The master file is the JSON exported from confirmed `ClinicalGovernance` transaction `a639cfee7ee8cb46d1f159a0cf073a27b7c96eb159efaea07fe5bb9a2065cf21` in `governance_rules`. Restoring it previews its settings as the next policy version. If the current confirmed policy already matches, there is nothing to publish.

[Complete exam walkthrough](../../CLINICAL_GOVERNANCE_REPORT.md#propose-a-manufacturer-rule-in-the-browser)
