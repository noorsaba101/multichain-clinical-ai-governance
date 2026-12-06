# multichain-clinical-ai-governance
An educational project using up to 517 normalized symptom features from MIMIC-IV-ED 2.2, three classifiers (Random Forest, SVM, and Gradient Boosting), and MultiChain rules for regional medicine lookup and governance auditing.

## Run both exam demos

Use 64-bit Windows and Python 3.11. Run the commands from the repository root in PowerShell.

### Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

If `python --version` already reports Python 3.11, `python -m venv .venv` also creates the environment. [Python virtual environments](https://docs.python.org/3.11/library/venv.html)

| Requirements file | Use |
|---|---|
| [requirements.txt](requirements.txt) | Both tabs in `app.py`. Installs Streamlit, NumPy, pandas, scikit-learn, joblib, threadpoolctl, pypdf, and cryptography. |
| [requirements-neural.txt](requirements-neural.txt) | Shared requirements plus PyTorch for a Python environment that needs PyTorch directly. The BioBERT installer below manages its own runtime. |
| [requirements-referral.txt](requirements-referral.txt) | Minimal dependencies for the standalone `referral_app.py` entry point. The shared app uses `requirements.txt`. |

### MultiChain nodes

Extract MultiChain Community 2.3.3 for Windows into a sibling folder named `multichain-windows-2.3.3`. The commands below use that layout. The clinical demo uses `ClinicalGovernance`. Live referral auditing uses `ReferralGovernance`. **Local rehearsal** runs in memory. [MultiChain Community download](https://www.multichain.com/download-community/)

| Chain | Local RPC port | Network port |
|---|---:|---:|
| `ClinicalGovernance` | `6488` | `6489` |
| `ReferralGovernance` | `6490` | `6491` |

On a fresh machine, create each chain you plan to use once.

```powershell
& '..\multichain-windows-2.3.3\multichain-util.exe' create ClinicalGovernance -default-network-port=6489 -default-rpc-port=6488
& '..\multichain-windows-2.3.3\multichain-util.exe' create ReferralGovernance -default-network-port=6491 -default-rpc-port=6490
```

Start each node in a separate PowerShell window. Use these same start commands for existing chains.

```powershell
& '..\multichain-windows-2.3.3\multichaind.exe' ClinicalGovernance -rpcbind=127.0.0.1 -rpcallowip=127.0.0.1
& '..\multichain-windows-2.3.3\multichaind.exe' ReferralGovernance -rpcbind=127.0.0.1 -rpcallowip=127.0.0.1
```

Once a new node is running, initialize its streams, audit filter, and first policy from a second terminal. Use the matching command for each new chain.

```powershell
.\.venv\Scripts\python.exe -m clinical_lab.governance setup
.\.venv\Scripts\python.exe -m clinical_lab.referral_chain setup
```

Keep the existing chain data under `%APPDATA%\MultiChain`. The app reads each chain's RPC credentials from its local `multichain.conf`. When reusing a referral chain, keep its matching local identity file under `results/referral-demo/`. [Clinical node operations](CLINICAL_GOVERNANCE_REPORT.md#restart-and-reproduce) · [Referral node operations](REFERRAL_REPORT.md#enable-live-referral-auditing)

### Clinical models

A fresh checkout needs `models/ed22_balanced/classifiers.joblib` for case predictions. The accompanying `metrics.json` populates the saved evaluation in the app. To train both locally, pass the unpacked credentialed MIMIC-IV-ED 2.2 release to the trainer. `--skip-csv` omits the feature export. Keep the training and app dependencies at the same versions when reusing trained artifacts. [Training and evaluation](CLINICAL_GOVERNANCE_REPORT.md#models-and-measured-results) · [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)

```powershell
.\.venv\Scripts\python.exe -m clinical_lab.train --ed-root '..\mimic-iv-ed-2.2' --skip-csv
```

The optional BioBERT tagger installs into a separate runtime under `models/biobert-symptom-runtime/`. Run its installer once while online. It installs the tagger and its Python dependencies, then checks extraction on a synthetic sentence. Case intake uses vocabulary matching when the tagger runtime is absent. [Published BioBERT symptom tagger](https://huggingface.co/pmaitra/en_biobert_ner_symptom)

```powershell
.\.venv\Scripts\python.exe -m clinical_lab.download_models
```

### Optional Ollama rule drafting

Install and start Ollama on the Windows computer hosting Streamlit. Download the model used by **Ollama** under **Preview method**. The app connects to `127.0.0.1:11434`. **Built-in parser** is available without Ollama. [Ollama for Windows](https://docs.ollama.com/windows) · [Model page](https://ollama.com/library/qwen2.5:3b)

```powershell
ollama pull qwen2.5:3b
ollama list
```

### Launch and verify

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [Blockchain Final Practical](http://127.0.0.1:8501). Use **Demo readiness → Check readiness** to verify the nodes and clinical models before the exam.

- **Clinical governance**. Run the seasonal flu example for Pakistan to compare medicine references. Use **Smart contract policy** to inspect the current rules, preview and approve a change, or apply the master baseline. [Clinical walkthrough](CLINICAL_GOVERNANCE_REPORT.md#show-the-pakistan-rule-and-compare-catalogs)
- **Collaborative referral**. Run a preset or custom referral with MultiChain auditing or in **Local rehearsal**. [Referral walkthrough](REFERRAL_REPORT.md#choose-a-policy-source-and-scenario)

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

The [live demo](clinical_lab/demo.py) maps BioBERT spans and vocabulary matches to the fitted symptom features. See [Clinical models](#clinical-models) to install the optional tagger.

## Governance rules

[The draft rule bundle](policies/classroom_rules.json) records the exact source, a short paraphrase, and the corresponding classroom check. HIPAA, GDPR, and PM&DC inform the audit-data policy. DRAP is the catalog source for the Pakistan lookup rule.

The [MultiChain runtime](clinical_lab/governance.py) publishes versioned rules to a rules stream and reads the confirmed version at request time. A separate audit stream records the version and decision. An approved [Stream Filter](blockchain/governance_filter.js) enforces event shape and catalog constraints. Catalog entries are for classroom demonstration and clinician review.
