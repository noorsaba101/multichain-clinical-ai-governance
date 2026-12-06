# Policy editor samples

Open **Clinical governance → Smart contract policy**. In **Rule text**, paste a text sample, select **Built-in parser**, and click **Preview rule**. Use **Ollama** for your own wording. In **Rule JSON**, paste a sample or use **Upload policy JSON** to fill the editable box, then click **Preview JSON rule**. Review the proposed change, tick **I approve this policy update**, and click **Approve and publish**.

| Sample | What to expect |
|---|---|
| Add Arsons as [text](add_arsons_manufacturer.txt) or [JSON](add_arsons_manufacturer.json) | Add `PK-MANUFACTURER` with `check.equals = ARSONS`. |
| [Change to Hilton](change_to_hilton_manufacturer.json) | Replace the active Arsons restriction with `HILTON`. |
| [Clear the restriction as text](clear_manufacturer_restriction.txt) | Remove `PK-MANUFACTURER`. Existing exclusions still apply. |
| Unsupported eligibility rule as [text](unsupported_require_eligibility.txt) or [JSON](unsupported_require_eligibility.json) | Explain that it needs a coded check. **Approve and publish** stays disabled. |
| [Version 3 master bundle](master_v3.json) | Clear the manufacturer restriction and all catalog exclusions while retaining both baseline rules. |

The master file is the JSON exported from confirmed `ClinicalGovernance` transaction `a639cfee7ee8cb46d1f159a0cf073a27b7c96eb159efaea07fe5bb9a2065cf21` in `governance_rules`. Click **Apply master policy** below **Current confirmed policy** to publish those settings directly as the next policy version. The status appears under the button, and the transaction ID appears below the editor. Pasting or uploading the same bundle in **Rule JSON** uses the preview and approval workflow. If the confirmed policy already matches the master, the app reports that no update is needed.

[Complete exam walkthrough](../../CLINICAL_GOVERNANCE_REPORT.md#propose-a-manufacturer-rule-in-the-browser)
