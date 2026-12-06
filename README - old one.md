# multichain-clinical-ai-governance

> This document records the earlier clinical demo. See the [main README](README.md#run-both-exam-demos) for the current app and setup instructions.

An educational project using up to 517 normalized symptom features from MIMIC-IV demo data, three classifiers (Random Forest, SVM, and Gradient Boosting), and MultiChain rules for regional medicine lookup and governance auditing.

[CLINICAL_GOVERNANCE_REPORT.md](CLINICAL_GOVERNANCE_REPORT.md) has the exam walkthrough, full ED training results, and verification of the live MultiChain filter. Launch the local app with:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

## Cohort and symptom coverage

From the repository root, audit the expanded vocabulary against the unpacked sibling MIMIC-IV-ED Demo 2.2 folder. The command uses only the Python 3.8+ standard library.

```powershell
python scripts/audit_ed_cohort.py --ed-root ..\mimic-iv-ed-demo-2.2 --vocab config/symptom_vocabulary.json --summary-only
```

The audit joins `edstays`, `triage`, and `diagnosis` by `stay_id` and `subject_id`. It prints aggregate JSON with visit and patient counts, exact ICD code sparsity, and support for selected ICD-10-CM chapters. The local demo yields 221 visits from 63 patients with a first-listed code and complaint text, and zero visits with an influenza code in any diagnosis position. Broad respiratory diagnoses are also sparse by first-listed ICD-10-CM code (three visits from two patients). These numbers guide label selection before training. [PhysioNet ED Demo 2.2](https://physionet.org/content/mimic-iv-ed-demo/2.2/), [CDC influenza code definitions](https://stacks.cdc.gov/view/cdc/123858/cdc_123858_DS1.pdf#page=4)

The [expanded vocabulary](config/symptom_vocabulary.json) has 517 candidate features, including all 11 [seasonal seed concepts](config/symptom_seed.json). The rest cover general clinical complaints and findings, using stable IDs from the CC0 Symptom Ontology release of 30 July 2026. The [builder](scripts/build_symptom_vocabulary.py) pins the source SHA256, prioritizes practical complaint terms, excludes ontology headings and flagged disease duplicates outside the explicitly selected complaints, and drops conflicting aliases. Vocabulary selection uses the ontology and a fixed set of project aliases independently of MIMIC visit text and labels. [Symptom Ontology release](https://github.com/DiseaseOntology/SymptomOntology/releases/tag/v2026-07-30), [OBO Foundry licensing](https://obofoundry.org/ontology/symp.html)

The full list contains 718 unique aliases. The audit found 40 of 517 concepts across 143 of the 221 linked visits (46 patients). The original seed covered 6 concepts across 15 visits. These counts are literal matches that can include negated or overlapping mentions. Model training will need a patient-grouped split, a train-only check for active features, and enough distinct patients in each label group. Omit `--summary-only` to see counts by concept, or omit `--vocab` to compare the original seed.

To rebuild the expanded vocabulary from the pinned release:

```powershell
curl.exe -fLo "$env:TEMP\clinical-symp-v2026-07-30.obo" "https://raw.githubusercontent.com/DiseaseOntology/SymptomOntology/v2026-07-30/src/ontology/symp.obo"
python scripts/build_symptom_vocabulary.py --obo "$env:TEMP\clinical-symp-v2026-07-30.obo"
```

The [live demo](clinical_lab/demo.py) takes a free-form prompt or text PDF, marks negated mentions, and can abstain. Its optional local symptom token classifier displays extra spans, and frozen BioBERT ranks normalization suggestions for unknown spans. [BioBERT](https://github.com/dmis-lab/biobert-pytorch), [symptom tagger](https://huggingface.co/d4data/biomedical-ner-all), [MACCROBAT annotations](https://datasetcatalog.nlm.nih.gov/dataset?q=0002572717)

## Governance rules

[The draft rule bundle](policies/classroom_rules.json) records the exact source, a short paraphrase, and the corresponding classroom check. HIPAA, GDPR, and PM&DC inform the audit-data policy. DRAP is the catalog source for the Pakistan lookup rule.

The [MultiChain runtime](clinical_lab/governance.py) publishes versioned rules to a rules stream and reads the confirmed version at request time. A separate audit stream records the version and decision. An approved [Stream Filter](blockchain/governance_filter.js) enforces event shape and catalog constraints. Catalog entries are for classroom demonstration and clinician review.
