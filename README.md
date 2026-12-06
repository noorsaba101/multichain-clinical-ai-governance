# multichain-clinical-ai-governance
An educational project using up to 517 normalized symptom features from MIMIC-IV-ED 2.2, three classifiers (Random Forest, SVM, and Gradient Boosting), and MultiChain rules for regional medicine lookup and governance auditing.

## Run both exam demos

Install the dependencies and start Streamlit once from the repository root.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [Blockchain Final Practical](http://127.0.0.1:8501) and select a main tab. Before the exam, open **Demo readiness** above the tabs and click **Check readiness**. It shows both MultiChain nodes and their active policy versions, checks BioBERT and the classifiers on synthetic input, and shows the DRAP master baseline alongside the active policy counts.

- **Clinical governance** uses the ClinicalGovernance MultiChain node. In **Run case**, select **Pakistan** and click **Run seasonal flu example** beside **Run case**. The shortcut picks a seasonal flu sample at random, fills the editable description, selects **Both catalogs**, and shows the sample name with the results. To rerun the same case, click **Run case**. The **Catalogs to show** dropdown also offers **Country catalog** and **International reference** for manual cases. Use **Sample case** beside the PDF upload to load a built-in case. Add new cases to [samples/cases](samples/cases/) and click the refresh icon beside **Sample case**. **Last run** shows the country, catalog choice, and policy version used for the displayed results. Use **View medicine references** below the run controls to go directly to the medicine references. **Annotated case** shows symptom highlights in the text from the last run. Select a phrase to see the matched symptom, status, and source. **Model outputs** shows the ensemble and compares model votes, probability percentages, and SVM decision scores. Expand **Raw model scores (JSON)** for the unrounded values. **Run again to apply changes** appears as you edit the case or change its settings and clears when a new run starts. The **Products stored**, **Before policy**, and **After policy** counts apply only to the Pakistan DRAP snapshot. Under each catalog result, the **MultiChain decision transaction ID** identifies the decision in `governance_events`. **Design & reference → Symptom extraction & diagnosis labels** explains the BioBERT and Vocabulary sources, symptom statuses, and ICD code mappings. In **Smart contract policy**, open **Current confirmed policy** and click **Read latest confirmed policy** to inspect the active settings and JSON. In **Rule text**, choose **Built-in parser** for example-style commands or **Ollama** for your own wording, then click **Preview rule**. The Ollama model shown alongside the preview methods runs on the computer hosting Streamlit. A valid preview enables the approval checkbox. **Apply master policy**, below **Current confirmed policy**, publishes the saved baseline as the next policy version. [Clinical governance report](CLINICAL_GOVERNANCE_REPORT.md)
- **Collaborative referral** supports live auditing through the ReferralGovernance node and an in-memory rehearsal. Run a preset or custom referral to see the labeled decision, delivered and removed field counts, and the retained history count. Expand **Audit events** for the JSON. The report is listed at the top of **Design & governance**. [Referral report](REFERRAL_REPORT.md)

## Cohort and symptom coverage

From the repository root, audit the expanded vocabulary against the unpacked sibling MIMIC-IV-ED Demo 2.2 folder. The command uses only the Python 3.8+ standard library.

```powershell
python scripts/audit_ed_cohort.py --ed-root ..\mimic-iv-ed-demo-2.2 --vocab config/symptom_vocabulary.json --summary-only
```

The audit joins `edstays`, `triage`, and `diagnosis` by `stay_id` and `subject_id`. It prints aggregate JSON with visit and patient counts, exact ICD code sparsity, and support for selected ICD-10-CM chapters. The local demo yields 221 visits from 63 patients with a first-listed code and complaint text, and zero visits with an influenza code in any diagnosis position. Broad respiratory diagnoses are also sparse by first-listed ICD-10-CM code (three visits from two patients). These numbers guide label selection before training. [PhysioNet ED Demo 2.2](https://physionet.org/content/mimic-iv-ed-demo/2.2/), [CDC influenza code definitions](https://stacks.cdc.gov/view/cdc/123858/cdc_123858_DS1.pdf#page=4)

The [expanded vocabulary](config/symptom_vocabulary.json) has 517 candidate features, including all 11 [seasonal seed concepts](config/symptom_seed.json). The rest cover general clinical complaints and findings, using stable IDs from the CC0 Symptom Ontology release of 30 July 2026. The [builder](scripts/build_symptom_vocabulary.py) pins the source SHA256, prioritizes practical complaint terms, excludes ontology headings and flagged disease duplicates outside the explicitly selected complaints, and drops conflicting aliases. Vocabulary selection uses the ontology and a fixed set of project aliases independently of MIMIC visit text and labels. [Symptom Ontology release](https://github.com/DiseaseOntology/SymptomOntology/releases/tag/v2026-07-30), [OBO Foundry licensing](https://obofoundry.org/ontology/symp.html)

The full list contains 718 unique aliases. The optional coverage audit finds 40 of 517 concepts across 143 demo visits (46 patients) and can include negated or overlapping matches. The model run uses the full credentialed release, a patient-grouped split, and equal class counts during training. The saved holdout metrics describe the vocabulary-matcher evaluation. The live BioBERT-plus-matcher pipeline has a synthetic readiness check. [Clinical evaluation](CLINICAL_GOVERNANCE_REPORT.md#models-and-measured-results)

To rebuild the expanded vocabulary from the pinned release:

```powershell
curl.exe -fLo "$env:TEMP\clinical-symp-v2026-07-30.obo" "https://raw.githubusercontent.com/DiseaseOntology/SymptomOntology/v2026-07-30/src/ontology/symp.obo"
python scripts/build_symptom_vocabulary.py --obo "$env:TEMP\clinical-symp-v2026-07-30.obo"
```

The [live demo](clinical_lab/demo.py) uses a ready-trained BioBERT symptom tagger for prompts and text PDFs. The app normalizes extracted spans to the existing vocabulary and sends present features to the classifiers. Install the tagger once from the repository root using the app's Python environment:

```powershell
python -m pip install -r requirements-neural.txt
python -m clinical_lab.download_models
```

The installer keeps the spaCy pipeline in an isolated local environment under `models/`. The app shows when it uses vocabulary-only extraction on a machine that still needs BioBERT installed. [Published BioBERT symptom tagger](https://huggingface.co/pmaitra/en_biobert_ner_symptom)

## Governance rules

[The draft rule bundle](policies/classroom_rules.json) records the exact source, a short paraphrase, and the corresponding classroom check. HIPAA, GDPR, and PM&DC inform the audit-data policy. DRAP is the catalog source for the Pakistan lookup rule.

The [MultiChain runtime](clinical_lab/governance.py) publishes versioned rules to a rules stream and reads the confirmed version at request time. A separate audit stream records the version and decision. An approved [Stream Filter](blockchain/governance_filter.js) enforces event shape and catalog constraints. Catalog entries are for classroom demonstration and clinician review.
