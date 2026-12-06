# Clinical AI Governance Practical

## Start here on the exam laptop

From the repository root in CMD or PowerShell, install dependencies before the first shared app run. Use the same Python for the installation and the launch.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [Blockchain Final Practical](http://127.0.0.1:8501). Above the task tabs, open **Demo readiness** and click **Check readiness** to see the current MultiChain policies, local model checks, and the DRAP master and active-policy counts. Then select **Clinical governance**. Use the [sample symptom PDF](output/pdf/synthetic-symptom-case.pdf) or enter the same prompt:

> I have fever, cough and body aches.

Open **Design & reference** for the saved model results, cohort and training details, symptom sources and statuses, diagnosis labels, governance history, and a short exam walkthrough. **Design & reference → Commands** shows the Streamlit and MultiChain instructions from this report with a copy button for each command.

### Choose which catalogs to show

The **Country** dropdown lists **Pakistan**, **United States**, and **Other country**. **Catalogs to show** controls the lookup for the model's prediction.

| Option | Lookup |
|---|---|
| **Both catalogs** | Shows the policy-filtered country catalog alongside the international reference list. Both lookups use the same prediction and produce separate audit records. |
| **Country catalog** | Uses the selected country's catalog under the active policy. Pakistan uses DRAP and the United States uses FDA references. |
| **International reference** | Shows the shared international reference list for any selected country. Use this option for **Other country**. |

**Last run** above the results shows the country, catalog choice, and confirmed policy version used for that run. **Run again to apply changes** appears as you edit the case text or change the country, catalog choice, or raw BioBERT spans setting. The notice clears when you start a new run and returns if the run fails and the inputs still differ from the last successful run. The last-run label updates when the next run succeeds.

### Show the Pakistan rule and compare catalogs

1. Start Streamlit and the existing MultiChain node using [Restart and reproduce](#restart-and-reproduce). From the repository root, run `python -m clinical_lab.governance status` in a second terminal. Check that the confirmed policy has neither a `PK-MANUFACTURER` rule nor any `PK-EXCLUDE-*` rules. To restore the unrestricted baseline, click **Apply master policy** below **Current confirmed policy** in **Smart contract policy** and wait for confirmation below **Apply master policy**. If the policy already matches the master, continue with the current version.
2. In **Run case**, choose **Country → Pakistan**. Click **Run seasonal flu example** beside **Run case** to pick a seasonal flu sample at random, fill the description, select **Both catalogs**, and run the case. The sample name appears above the results. Under **Model outputs**, confirm **Ensemble · Influenza**. Compare the model votes and class scores across the table. Random Forest and Gradient Boosting show probability estimates as percentages. SVM shows signed decision scores. Expand **Raw model scores (JSON)** for the unrounded values.
3. Click **View medicine references** below the run controls. Read the Pakistan DRAP-only counters in the **Pakistan DRAP product references** panel. **Before policy** counts the influenza matches in the DRAP snapshot. The unrestricted baseline is **581 Products stored → 15 Before policy → 15 After policy**. Pick any matched row and show its registration number, **DRAP listing**, and **View evidence** links. The international panel shows four active ingredients.
4. In **Smart contract policy → Rule text**, enter `For Pakistan, include only manufacturer Arsons.` choose **Built-in parser**, and click **Preview rule**. Show the preview changing the Pakistan influenza catalog from **15 → 1**, and expand the policy JSON to show `PK-MANUFACTURER` with `check.equals = ARSONS`.
5. Tick **I approve this policy update** and click **Approve and publish**. The receipt labels the **MultiChain policy transaction ID**. The app checks the transaction every two seconds until it is confirmed. In **Run case**, keep the same description, **Pakistan**, and **Both catalogs**, then click **Run case**.
6. Show **581 Products stored → 15 Before policy → 1 After policy**. The surviving row is **Arsomivir**, registration **106262**. The ensemble still selects influenza and the international comparison still shows four ingredients. This shows that the policy filters the catalog after the condition match.
7. In **MultiChain streams**, click **Read latest stream items**. Open the new version in `governance_rules`. Match its outer `txid` to `data.json.policy_txid` in the new `governance_events` records.
8. Restore the unrestricted baseline with **Smart contract policy → Apply master policy** below **Current confirmed policy**. Once the transaction is confirmed, click **Run case** with the same inputs to show **581 → 15 → 15** again.

If Sir asks for a Stream Filter rejection test, run `python -m clinical_lab.governance test-filter` and point to `CATALOG_NOT_ALLOWED` for the attempted Pakistan lookup using the global catalog.

For an abstention example, use “No fever and no cough. I have a headache.” The system marks the negated symptoms, explains that there are too few usable symptoms, and suggests consulting a clinician if the symptoms are real.

Use synthetic case text or an unencrypted PDF with selectable text. The browser app and RPC bind to localhost. The current catalog covers the influenza demo. Other diagnosis groups and abstentions display an explanation and a next step for real symptoms. The other-condition group contains many possible causes, and even the respiratory infection group does not identify a specific cause. Treatment choice requires a clinician to evaluate the cause, severity, and relevant patient factors. The app displays catalog references for that review and does not issue prescriptions or check pharmacy stock. [CDC on diagnosis from overlapping symptoms](https://www.cdc.gov/flu/testing/index.html), [WHO clinical guidance](https://www.who.int/publications/i/item/9789240097759/)

## Dataset and cohort selection

We chose **MIMIC-IV-ED 2.2** because it pairs free-text chief complaints collected at triage with visit-level diagnosis codes. It includes enough influenza and other acute respiratory infection cases for a separate test set. Patient identifiers let us keep repeat visits by the same person on one side of the split.

The open [ED Demo 2.2](https://physionet.org/content/mimic-iv-ed-demo/2.2/) helped us check the table joins. Its 221 eligible visits came from 63 patients, and the influenza code search returned zero visits. Training and testing an influenza class requires positive cases in both patient groups, so we used the full credentialed release.

| Dataset or cohort | Visits | Distinct patients |
|---|---:|---:|
| All ED visits in the release | 425,087 | 205,504 |
| Analysis cohort with a complaint and first-listed code | 423,967 | 205,121 |
| First-listed influenza | 1,740 | 1,696 |
| Other first-listed acute respiratory infection | 12,582 | 10,536 |
| Other first-listed condition | 409,645 | 201,327 |

The target is the first-listed billing group, which can differ from a laboratory-confirmed diagnosis. The credentialed release and visit-level artifacts are stored locally. Patient records and raw case text stay off-chain. [PhysioNet ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/), [PhysioNet responsible use](https://www.physionet.org/news/post/llm-responsible-use/)

In plain language, emergency department coders assigned a diagnosis code for each visit. We put the first-listed code into one of our three groups. During training, the model sees the arrival symptoms and learns to predict that group. The group is the dataset's label for the visit. Each output is a group prediction.

- **Influenza** is the only group connected to medicine references in this demonstration.
- **Other acute respiratory infection** covers training codes for conditions such as the common cold, acute bronchitis, and pneumonia. The model has one shared label for them. [WHO ICD-10 reference](https://icd.who.int/browse10/content/statichtml/icd10volume2_en_2016.pdf#page=98)
- **Other condition** covers the remaining first-listed codes, including many digestive conditions, injuries, and symptom-only codes. The model cannot tell which of those applies to a new case.

Additional medicine lookups would need a reliably distinguishable target diagnosis, patient-level evaluation, and a separate clinician-reviewed treatment reference for that diagnosis and region. The governance rule constrains the catalog lookup after prediction.

The training script joins `edstays`, `triage`, and `diagnosis` on both patient and visit. It selects the first-listed code (`seq_num = 1`). Influenza uses ICD-9-CM 487–488 and ICD-10-CM J09–J11. Other acute respiratory infection uses ICD-9-CM 460–466 or 480–486 and ICD-10-CM J00–J06, J12–J18, or J20–J22. All other first-listed codes form the third label. Codes and patient IDs are used for labels and grouping only. [CDC influenza group](https://stacks.cdc.gov/view/cdc/123858/cdc_123858_DS1.pdf#page=4), [CMS ICD-10-CM respiratory chapter](https://www.cms.gov/files/document/icd2019-cm-tabular-list-disease-and-injuries-pdf.pdf#page=570)

**Pneumonia within the respiratory group.** An aggregate check of the full MIMIC-IV-ED 2.2 analysis cohort found that **7,486 of 12,582** visits in Other acute respiratory infection had a first-listed pneumonia code (ICD-9-CM 480–486 or ICD-10-CM J12–J18). The count covers pneumonia broadly. Community-acquired status requires separate clinical documentation. The current models predict the broader group, so a pneumonia medicine lookup would need a separately confirmed condition. See **Design & reference → Data & training** for the cohort finding and **Design & reference → Symptom extraction & diagnosis labels** for the ICD code ranges and symptom status examples.

## Models and measured results

The [trainer](clinical_lab/train.py) used the 517-column symptom vocabulary and negation-aware matcher. Live intake uses BioBERT spans with the same feature IDs. The archived scores describe the original matcher-based training and evaluation. It excludes vocabulary terms that directly name the target respiratory diagnoses. The 70/30 patient split yields 143,584 training patients and 61,537 held-out patients, with zero overlap.

**Training balance.** After splitting, each model fits **7,206 examples per class**, or 21,618 examples in total. The influenza class repeats visits from 743 unique training visits. The training set keeps 7,206 other acute respiratory infection visits and samples 7,206 other-condition visits without replacement. The fitted models use 111 active symptom features.

**Three prediction classes.** Each of the three models predicts one of the same labels: **influenza**, **other acute respiratory infection**, or **other billed condition**. The third class contains visits whose first-listed code falls outside the first two groups.

**Two evaluation measures.** Of 127,872 held-out visits, 86,073 (67.31%) have at least one feature seen during training.

- **Accuracy on 897 equal-count visits** divides the number of correct predictions by 897. The fixed subset contains 299 distinct visits from each of the three classes. The ensemble got 575 of 897 right, or **64.10%**.
- **Balanced accuracy on 86,073 covered visits** calculates recall for each class using all covered visits. Class recall is the number of correctly predicted visits in that class divided by the number of visits truly in that class. The three recalls then have equal weight. For the ensemble, `(47.83% + 60.80% + 80.44%) / 3 = 63.02%`. [Balanced accuracy definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)
- **Majority baseline.** Always answering “other billed condition” gets 299 of 897 visits right on the equal-count subset. On the larger holdout, its class recalls are 0%, 0% and 100%. Both calculations give **33.33%**.

| Model | Accuracy on 897 equal-count visits | Balanced accuracy on 86,073 covered visits | Influenza recall | Other respiratory recall | Other-condition recall |
|---|---:|---:|---:|---:|---:|
| Random Forest | 63.32% | 62.68% | 45.48% | 58.96% | 83.60% |
| Linear SVM | 64.21% | 63.15% | 49.83% | 59.61% | 80.01% |
| Histogram Gradient Boosting | 63.55% | 62.94% | 48.49% | 61.44% | 78.88% |
| Majority-vote ensemble | 64.10% | 63.02% | 47.83% | 60.80% | 80.44% |
| Always predict the majority class | 33.33% | 33.33% | 0.00% | 0.00% | 100.00% |

Balancing gives each class equal influence during training and evaluation. The classifier still has to distinguish cases from short chief complaints that can share the same symptoms. On the original class mix, always answering “other” reaches 96.04% raw accuracy while detecting no influenza or other respiratory cases. The ensemble’s 1.60% influenza precision on that same class mix shows why this is a classroom demonstration.

An ensemble tie counts as an incorrect prediction in the evaluation. The live app also abstains with fewer than two supported symptoms.

The training script saves the full evaluation, including raw accuracy on the original class mix, to `models/ed22_balanced/metrics.json`. In the browser, **Design & reference → Model performance** reads that file and shows the held-out results. **Design & reference → Data & training** shows the patient split and class counts. Running a new case uses the trained models and leaves the archived scores unchanged. To reproduce the run, use:

```powershell
python -m clinical_lab.train --ed-root ..\mimic-iv-ed-2.2
```

This writes `features.csv.gz`, `classifiers.joblib`, and `metrics.json` under `models/ed22_balanced/`. The CSV stores one row per visit, a training repeat count and an equal-count holdout flag. It omits raw complaints and source patient and visit identifiers. A per-export patient group links a patient's rows within the file. Keep it local.

## Four roles and where BioBERT fits

1. **Coordinator** accepts a text prompt or extracts text locally from an uploaded PDF.
2. **Governance agent** fetches the newest confirmed policy from MultiChain and logs the request before NLP runs.
3. **Symptom agent** runs the ready-trained BioBERT tagger locally, normalizes its spans to the approved symptom vocabulary, and assigns a status to each mention. Vocabulary matches cover known phrases the tagger misses. Only present normalized features enter the prediction step.
4. **Prediction agent** runs Random Forest, SVM, and Gradient Boosting and votes. The governance agent selects the source catalog and records the result. The coordinator returns the response.

The live intake also maps common phrases such as “loose stool” and “soreness in the throat” to existing symptom features. An implausible Celsius reading asks the user to check the unit before the models vote. The measured temperature is not a model feature.

The app uses the published `pmaitra/en_biobert_ner_symptom` spaCy checkpoint. Its authors trained it to tag symptoms in clinical text. An annotated benchmark such as MACCROBAT supplies reference symptom spans for evaluating extraction. The MIMIC-IV-ED diagnosis codes supply visit labels for the separate classifier evaluation. [Published BioBERT symptom tagger](https://huggingface.co/pmaitra/en_biobert_ner_symptom)

The coordinator sends explicit messages between the roles and renders a structured reply. This implementation uses local NLP and a deterministic coordinator. The role interface can be adapted to the separate collaborative-agent case in the exam.

Try “I feel pain in my back” and “I have no pain in my back.” Open **Raw BioBERT spans** to see the tagger output. The symptom table shows the normalized backache feature and its status. Only the present case passes backache to the prediction step. Both one-symptom examples are below the two-feature minimum for a classifier vote.

### What the PDF and NLP steps read

The PDF upload is designed for fictional symptom reports with selectable text. Uploading a PDF immediately fills the editable description with text extracted by Python's `pypdf`. You can review or edit the description before clicking **Run case**. A different upload replaces the description. The symptom agent runs BioBERT on the displayed text, maps the spans to vocabulary features, and marks negated and other-person mentions. **Show raw BioBERT spans** controls whether the raw entities are displayed. The PDF path has no OCR or structured prescription reader. A text-based prescription could be extracted as plain text, but the app has no workflow for identifying medications, doses, or directions and checking them against policy.

### Annotated case

Above **Symptoms** and **Model outputs**, **Annotated case** highlights the extracted phrases in the original text from the last successful run. The badges read **Present**, **Negated**, **Uncertain**, or **Other person**. Select a phrase to see the matched text, standard symptom, status, and the source that found it. Repeated phrases are highlighted separately. The annotated text stays in the local app session.

### Symptom statuses

In the Symptoms table, **Source** shows how each mention was found. **BioBERT** identifies a phrase and the app maps it to a standard symptom, such as "body aches" to "muscle pain." **Vocabulary** matches the phrase directly against the built-in symptom names and aliases, as with "chills" in the family-story sample.

**Status** describes what the surrounding text says about the symptom. The reference tables are available in **Design & reference → Symptom extraction & diagnosis labels**.

| Status | Meaning | Example |
|---|---|---|
| `present` | The symptom is reported for the person being assessed. | “I have a cough.” |
| `negated` | The text says the symptom is absent. | “I have no cough.” |
| `uncertain` | The text reports the symptom as a possibility. | “I might have chills.” |
| `other_person` | The symptom belongs to someone else mentioned in the case. | “My sister has fever, cough, and body aches.” |

Only `present` mentions that map to features supported by the fitted models count toward a prediction. Repeated mentions of the same feature count once. In the [family story sample](samples/cases/symptom_family_story.txt), the sister's symptoms are marked `other_person`, the speaker's cough and fever are negated, and the speaker's possible chills are uncertain. Fewer than two supported symptoms remain, so the app displays **No diagnosis group selected**.

**How the prediction is made.** The symptom agent combines normalized BioBERT spans and vocabulary matches into the existing symptom features. Random Forest, SVM, and Gradient Boosting each vote for a diagnosis group, and the ensemble uses the majority vote.

## MultiChain governance

The dedicated **ClinicalGovernance** chain uses localhost RPC **6488** and network port **6489**. MultiChain stores versions of the approved rules in `governance_rules` and compact decisions in `governance_events`. The app fetches the newest confirmed rule version for each case and updates the ignored `results/latest_governance.json`.

**Verify a result.** Under each catalog result, **MultiChain decision transaction ID** identifies the decision record. Match it to the outer `txid` of a recent item in `governance_events`. **Governance policy and agent messages** also shows the request and decision IDs and the policy transaction ID from `governance_rules`.

**View both streams.** In the browser, open the **MultiChain streams** tab, click **Read latest stream items**, and choose a stream tab. Open a JSON item to see its transaction ID and data. In `governance_events`, compare the item's `policy_txid` with the transaction ID of the corresponding policy version in `governance_rules`. The viewer reads the existing chain without publishing a transaction.

### Policy versions to show in the exam

| Version | Transaction prefix | What changed |
|---|---|---|
| 1 | `0ad547985efd` | Published the baseline rules. `AUDIT-MINIMUM-DATA` limits the audit record to approved fields such as country, catalog ID, policy transaction ID, and decision. `PK-MEDICINE-CATALOG` requires `catalog_id = DRAP_PK` for a governed Pakistan lookup. |
| 2 | `1adf30ddbf13` | Kept the baseline rules and added `PK-MANUFACTURER`. Its check required `manufacturer_id = ARSONS` in the Pakistan catalog, so the governed lookup returned only the Arsons entry. |
| 3 | `a639cfee7ee8` | Removed `PK-MANUFACTURER` and kept both baseline rules. All manufacturers in the saved Pakistan catalog became eligible again. |

1. In the browser, open **MultiChain streams → Read latest stream items → governance_rules**. Expand the items with the key `clinical-ai`.
2. In each item, expand `data → json`. Point to `bundle_id`, `version`, and `rules`. Find the relevant `rule_id`, then expand its `applies_to` and `check` objects. In version 2, show `PK-MANUFACTURER` with `check.equals = ARSONS`. In version 3, show that the two baseline rule IDs remain and the manufacturer rule is absent.
3. Check the outer `confirmations` and `txid`. All three bundles were published with `status: active`. The app uses the highest confirmed active version. Check the stream on exam day to see whether a newer version is active. The earlier records remain in the stream as history.
4. To show which policy a lookup used, open **governance_events** and match the event's `data.json.policy_txid` to the rule item's outer `txid`. A new lookup uses the latest confirmed policy. Old events keep their original references.

### View streams from CMD

Run `getinfo` to confirm that the node responds and reports the chain name `ClinicalGovernance`. Then list the streams and read their latest records:

```bat
"C:\D\PhD\1\Blockchain\final-practical\multichain-windows-2.3.3\multichain-cli.exe" ClinicalGovernance getinfo
"C:\D\PhD\1\Blockchain\final-practical\multichain-windows-2.3.3\multichain-cli.exe" ClinicalGovernance liststreams
"C:\D\PhD\1\Blockchain\final-practical\multichain-windows-2.3.3\multichain-cli.exe" ClinicalGovernance liststreamitems governance_rules
"C:\D\PhD\1\Blockchain\final-practical\multichain-windows-2.3.3\multichain-cli.exe" ClinicalGovernance liststreamkeyitems governance_rules clinical-ai false 10 -10
"C:\D\PhD\1\Blockchain\final-practical\multichain-windows-2.3.3\multichain-cli.exe" ClinicalGovernance liststreamitems governance_events false 10 -10
```

The rules commands show up to 10 items. The `liststreamkeyitems` command shows only items under the `clinical-ai` key, including earlier policy versions. The audit command requests the latest 10 items. To request the latest 25 audit items, run:

```bat
"C:\D\PhD\1\Blockchain\final-practical\multichain-windows-2.3.3\multichain-cli.exe" ClinicalGovernance liststreamitems governance_events false 25 -25
```

[MultiChain stream API](https://www.multichain.com/developers/json-rpc-api/)

### Pakistan catalog routing

The examiner selects **Pakistan** in the Country dropdown or passes `--country PK` on the command line. The [classroom policy](policies/classroom_rules.json) contains `PK-MEDICINE-CATALOG`, a project rule that restricts a governed Pakistan lookup to `DRAP_PK`. Setup publishes this rule bundle to MultiChain. At runtime the app reads the confirmed policy, checks it against the route, and records the policy transaction ID with the decision. The Stream Filter checks that the Pakistan lookup event uses the required catalog ID. HHS, GDPR and PM&DC references inform the separate minimum-data audit rule.

### How governance rules are interpreted

**How to explain it in the exam.** The model predicts the diagnosis group. Governance controls which medicine references the app can show. A future optional LLM could explain the references that passed those rules. Python and the MultiChain Stream Filter would still enforce the supported rules.

The governance component reads structured JSON. Python validates the recognized rule IDs and their expected checks, selects the catalog by country and mode, and applies a supported manufacturer restriction to its catalog entries. The deployed JavaScript Stream Filter separately enforces the audit record shape and the Pakistan catalog requirement on `governance_events`. The filter checks each audit item. Its code does not interpret prose or load new rule documents from `governance_rules`. The NLP component processes case text, while policy `sources` fields are citations for people to read.

A supported update, such as choosing a manufacturer already in the demo catalog, can be published as a higher policy version without editing code. Use the [manufacturer walkthrough](#publish-a-supported-policy-update) below. A new rule type, such as a patient eligibility check, needs a defined input and a tested implementation in Python. If MultiChain must enforce the new rule on audit items, update and test the Stream Filter and approve the revised filter for the stream.

The MIMIC-IV-ED triage complaint supplies the symptom features, and the first-listed ICD code supplies the training label. The app keeps medicine references in a separate catalog. Individual symptoms have no associated drug entry in this pipeline. An influenza prediction triggers the reference lookup, and the selected country and governance policy determine which catalog entries appear. Other diagnosis groups and abstentions return an empty medicine list.

**Pakistan catalog snapshot.** The [local DRAP snapshot](config/drap_snapshot.json) records **581 distinct registrations** retrieved on **5 December 2026** from **31 public PharmaPrice Index pages**. It includes products across multiple categories and preserves their registration numbers, manufacturers, listed compositions, and source pages. Each registration is counted once. The snapshot is a sample of the public index. [DRAP PharmaPrice Index](https://e.dra.gov.pk/public/price)

**How the app narrows it.** The model's influenza label selects the influenza evidence in [catalog configuration](config/catalogs.json). The app matches **15 registered product entries** through their listed ingredient, oseltamivir, using the **Pakistan NIH** seasonal influenza advisory as the ingredient-level reference. The advisory discusses oseltamivir in the context of hospitalized severe, complicated, or progressive influenza. The product listing documents the local registration and composition. A product-specific indication requires its own Summary of Product Characteristics. The output table labels the evidence level and gives separate links for the product and the evidence. The final count reflects the confirmed Pakistan policy. [Pakistan NIH influenza advisory, p. 3](https://www.nih.org.pk/wp-content/uploads/2026/11/Advisory%20for%20prevention%20and%20control%20of%20Seasonal%20Influenza%20%282026-2027%29.pdf#page=3) · [DRAP guidance on therapeutic indications](https://www.dra.gov.pk/wp-content/uploads/2022/10/SmPC-Guideline-15.10.22.pdf#page=13)

The current evidence table covers influenza. A later pneumonia, common cold, or bronchitis lookup would need evidence for a specific condition and a way to select that condition. The same local snapshot and policy filters can support those additions.

The snapshot ships with the repository. To refresh the same sampled pages from the repository root, run `python -m clinical_lab.drap --date YYYY-MM-DD` using the date of retrieval. Review the new counts before repeating the exam walkthrough.

| Product | Manufacturer ID | DRAP registration |
|---|---|---|
| Arsomivir | `ARSONS` | [106262](https://e.dra.gov.pk/public/price?page=906) |
| Ozenta | `HILTON` | [042218](https://e.dra.gov.pk/public/price?page=1011) |
| Oslem | `HIGH_Q` | [089180](https://e.dra.gov.pk/public/price?page=455) |
| Oselvir | `TITLIS` | [106021](https://e.dra.gov.pk/public/price?page=215) |
| Mediosta | `MEDIPAK` | [107264](https://e.dra.gov.pk/public/price?page=221) |

**International comparison sources.** The comparison lists oseltamivir, baloxavir marboxil, zanamivir, and peramivir. These are the four FDA-approved antivirals the CDC lists for recently circulating flu viruses in the US. The comparison also links to WHO clinical guidance for its original two reference entries. Both modes use the same model prediction and record separate audit events. The US governed route uses the DailyMed example. [Local catalog](config/catalogs.json), [FDA antiviral list](https://www.fda.gov/drugs/buying-using-medicine-safely/influenza-flu-antiviral-drugs-and-related-information), [WHO influenza guidance](https://www.who.int/publications/i/item/9789240097759/)

**Product records and treatment guidance.** DRAP is the source for product listings. Pakistan's NIH seasonal influenza advisory is a separate public clinical reference and discusses oseltamivir for severe, complicated, or progressive illness in hospitalized patients. The classroom catalog was assembled from public sources and has not received independent clinical review. Selecting treatment for an individual requires clinical assessment of factors such as when symptoms started, severity, age, pregnancy, kidney function, and contraindications. The app shows reference entries in catalog order after an influenza vote. Applicable governance rules determine which catalog and manufacturers appear. [Pakistan NIH seasonal influenza advisory, page 3](https://www.nih.org.pk/wp-content/uploads/2026/11/Advisory%20for%20prevention%20and%20control%20of%20Seasonal%20Influenza%20%282026-2027%29.pdf#page=3), [CDC guidance for clinicians](https://www.cdc.gov/flu/hcp/antivirals/summary-clinicians.html)

The [Stream Filter](blockchain/governance_filter.js) checks event type, permitted fields and formats, and the correct catalog identifier for the region. Its permitted event values keep patient information off-chain. A missing country, a Pakistan lookup using the global catalog, and an extra prompt field were rejected by the **real local MultiChain 2.3.3 node**. Model inference, manufacturer selection, and checks against the reference catalog run in Python. The filter does not fetch web pages or verify pharmacology. [MultiChain Smart Filters](https://www.multichain.com/developers/smart-filters/)

| Real filter test | Observed result |
|---|---|
| Valid Pakistan lookup | Accepted, transaction `de30e8732fc91f1e5d0a27db042e350fc4c12d5f86e33d0eb1ac517b4be83f3c` |
| Pakistan lookup with a global catalog | `CATALOG_NOT_ALLOWED` |
| Missing country code | `MISSING_REQUIRED_FIELD` |
| Extra prompt field | `UNAPPROVED_AUDIT_FIELD` |

The Streamlit form and CLI were exercised using synthetic text, and the PDF path was tested using a synthetic text PDF. The three classifiers voted for influenza on the positive demonstration case and the app used separate Pakistan and international reference catalogs. The source-linked decisions were read back from the live stream. A manufacturer update in version 2 reduced the Pakistan results to one Arsons entry without changing the model output or the international comparison. Version 3 restored the unrestricted classroom catalog. Its policy transaction is `a639cfee7ee8cb46d1f159a0cf073a27b7c96eb159efaea07fe5bb9a2065cf21`.

View the active policy or rerun the filter checks:

```powershell
python -m clinical_lab.governance status
python -m clinical_lab.governance test-filter
```

### Propose a manufacturer rule in the browser

Use [Show the Pakistan rule and compare catalogs](#show-the-pakistan-rule-and-compare-catalogs) for the complete **581 → 15 → 1** walkthrough and the restore steps.

To demonstrate an unsupported rule, enter `Require an eligibility field before lookup.` in **Rule text** with **Built-in parser** selected and click **Preview rule**. The editor explains why publication is disabled. When the built-in parser cannot recognize the wording, the error also points to **Ollama** for rephrased requests using supported rule types.

For JSON input, open **Smart contract policy → Rule JSON**. Paste one of the [sample policy files](samples/policies/README.md) or select it with **Upload policy JSON**. The upload fills the editable **Policy JSON** box. Review the contents and click **Preview JSON rule**:

- [Add Arsons](samples/policies/add_arsons_manufacturer.json) adds `PK-MANUFACTURER`. Once Arsons is active, [Change to Hilton](samples/policies/change_to_hilton_manufacturer.json) replaces it with `HILTON`. To test another supported manufacturer, edit `check.equals` in the single-rule JSON. To run a US case, choose **Run case → Country → United States**. The app already uses `FDA_US` for the governed US route. The `country_code` in `PK-MEDICINE-CATALOG` defines the baseline rule's scope.
- [Unsupported eligibility rule](samples/policies/unsupported_require_eligibility.json) shows a message that the rule needs a coded check and tests. **Approve and publish** stays disabled.
- [Version 3 master bundle](samples/policies/master_v3.json) contains the JSON exported from confirmed transaction `a639cfee7ee8cb46d1f159a0cf073a27b7c96eb159efaea07fe5bb9a2065cf21`. Click **Apply master policy** below **Current confirmed policy** to publish the saved v3 settings as the next policy version. The confirmation status updates below **Apply master policy**. The transaction ID appears below the rule editor. If you paste or upload the master file manually, click **Preview JSON rule**, then approve and publish the preview. The earlier v3 record remains part of the history. If the current policy already matches, the editor reports that no update is needed.

At the top of **Smart contract policy**, expand **Current confirmed policy** and click **Read latest confirmed policy**. The panel shows the active manufacturer settings, exclusions, version, MultiChain transaction ID, and full policy JSON.

The editor converts supported text or JSON into the next version of the Pakistan catalog policy. A complete bundle must retain the current baseline rules and policy metadata. The approval action publishes using the local node's configured publishing wallet. It checks the base policy again immediately before submitting. A stale preview or an unconfirmed policy update requires checking the stream and previewing again. The free-form input stays in the browser session's app state. The published item contains validated policy JSON.

### Try runtime exclusions

In **Smart contract policy → Rule text**, preview one of these requests:

- `For Pakistan, exclude manufacturer Arsons.` With the unrestricted catalog, this removes Arsomivir.
- `For Pakistan, exclude active ingredient oseltamivir.` The catalog still has 15 influenza matches before policy. The exclusion reduces the **After policy** count to 0.
- `For Pakistan, exclude registration number 106262.` This removes the single product with that registration number.

The preview shows the current and proposed rules, the number of Pakistan catalog products before and after, and the exact JSON to approve. Click **Approve and publish** and wait for the transaction status to show **Confirmed**. Rerun the same fictional seasonal flu case with **Pakistan** and **Both catalogs** and compare the Pakistan result with the international references. **For Pakistan, clear all exclusions.** clears the three exclusion lists. **Apply master policy** restores the saved v3 baseline as a new version. It clears the manufacturer restriction and all exclusions while keeping the DRAP routing and minimum-data audit rules. Include-only manufacturer rules keep existing exclusions in force.

Choose a **Preview method** below the rule text, then click **Preview rule**. **Built-in parser** handles the commands above. **Ollama** shows a loader while `qwen2.5:3b` translates other phrasings on the computer hosting Streamlit. For example, try a request such as “Leave medicines made by Hilton out of the Pakistan results.” The editor shows the interpreted action and validated target. If Ollama disagrees with a supported command, the preview uses the built-in interpretation and shows the difference. MultiChain stores the approved JSON in `governance_rules`. Python applies the product exclusions. The MultiChain Stream Filter checks audit fields and catalog routing. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

### Publish a supported policy update

To show an instructor-supplied manufacturer rule, publish a new policy version, run the **same** synthetic prompt again, and inspect the returned policy version and references. `ANY` publishes a later version that clears the classroom manufacturer restriction.

```powershell
python -m clinical_lab.governance set-manufacturer --manufacturer ARSONS
python -m clinical_lab.governance status
python -m clinical_lab.governance set-manufacturer --manufacturer ANY
```

## Restart and reproduce

The two streams live on the existing Windows chain `ClinicalGovernance`. `governance_rules` holds the policy versions and `governance_events` holds the audit transactions. The chain's data directory is `%APPDATA%\MultiChain\ClinicalGovernance`, and the app connects to RPC port `6488`. Streamlit is a separate process on `127.0.0.1:8501`.

**Locking and restarting.** Windows+L locks the session and leaves the apps running while the laptop stays awake. Sleep or hibernation can pause service until the laptop wakes. Signing out, shutting down, or rebooting means you should check the processes and start any that stopped. The confirmed stream items and filter approval are stored with the chain. When you reuse the same chain and data directory, you do not need to republish them. If a write was still pending when power was lost, check its transaction ID before submitting it again. [Windows lock and sign-out](https://support.microsoft.com/en-us//accounts-billing/security/user-account-access-in-windows), [Windows power states](https://learn.microsoft.com/en-us/windows/win32/power/system-power-states), [MultiChain data streams](https://www.multichain.com/developers/data-streams/)

### Start the existing MultiChain node

If the node is stopped, start it in a separate CMD window from the repository root:

```bat
..\multichain-windows-2.3.3\multichaind.exe ClinicalGovernance -rpcbind=127.0.0.1 -rpcallowip=127.0.0.1
```

In a second window, use the commands under **View streams from CMD** to verify that the node responds. To see the active policy version, run this from the repository root in CMD or PowerShell:

```bat
python -m clinical_lab.governance status
```

### Start and stop Streamlit

Before the first shared app run, install the dependencies from the repository root with the Python you will use to launch Streamlit.

```powershell
python -m pip install -r requirements.txt
```

Start the shared app from CMD:

```bat
cd /d "C:\D\PhD\1\Blockchain\final-practical\multichain-clinical-ai-governance"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Use **Ctrl+C** in the terminal that started Streamlit to stop it. If that terminal is unavailable, open another CMD window and find the PID in the last column of the line for local address `127.0.0.1:8501`:

```bat
netstat -ano | findstr ":8501" | findstr LISTENING
tasklist /FI "PID eq 12345"
taskkill /PID 12345 /F
```

Replace `12345` with the PID from the listener and confirm it is the Streamlit Python process before running `taskkill`. An empty listener check means the app is already stopped or using a different port.

In **PowerShell**, use these equivalents and replace the example PID with the value under `OwningProcess`:

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen | Select-Object OwningProcess
Stop-Process -Id 12345
```

The shared Streamlit app serves both tabs at port `8501`. The clinical MultiChain node runs on RPC port `6488`. To publish referral audit events, start the referral node as well. [Referral node setup](REFERRAL_REPORT.md#enable-live-referral-auditing)

### Sample cases and fresh setup

Leave the Streamlit window open. Open [the browser app](http://127.0.0.1:8501) to paste a prompt or upload a PDF. Choose **Sample case** beside the PDF upload to fill the editable description before running. The picker lists one file per case name under [samples/cases](samples/cases/) and prefers TXT when a PDF has the same name. After adding a file, click the refresh icon beside **Sample case**. The [sample index](samples/README.md) links to matching PDFs and text prompts with observed model outputs. For a second Pakistan catalog demonstration, select **Country → Pakistan**, then click **Run seasonal flu example**. This fills the description with a randomly selected seasonal flu sample, selects **Both catalogs**, and runs it. Use **Run case** to repeat the current sample. For other ensemble groups, the results panel explains why the flu catalog is empty.

Do not create a new chain over an existing data directory. On a fresh machine only, first create the dedicated chain with `multichain-util.exe create ClinicalGovernance -default-network-port=6489 -default-rpc-port=6488`. After starting it, run `python -m clinical_lab.governance setup`. This compiles and creates the filter if needed, approves it specifically for the audit stream, and publishes the initial confirmed rules. Credentials are read from the dedicated node's local config file. To stop it, use `..\multichain-windows-2.3.3\multichain-cli.exe ClinicalGovernance stop`.

For a clean Python 3.10 or 3.11 environment, run `python -m pip install -r requirements-neural.txt`, then run `python -m clinical_lab.download_models` to install the ready-trained BioBERT tagger in the project's isolated model environment. The tagger runs locally during the demo.

Run lightweight checks with `python -m unittest discover -s tests -v`.
