# Fictional symptom cases

Each case comes as a selectable-text PDF and a plain-text prompt. The filenames describe the scenario used to write the symptoms. The model's three output groups are influenza, other acute respiratory infection, and other condition. It can also abstain. Use the influenza case to show the Pakistan catalog comparison. Use the other cases to explain the model's scope and why an output can differ from the filename.

| Fictional scenario | Inputs | Observed ensemble output |
|---|---|---|
| Influenza-like symptoms | [PDF](cases/symptom_influenza.pdf) · [text](cases/symptom_influenza.txt) | Influenza |
| Heart attack warning signs | [PDF](cases/symptom_heart_attack.pdf) · [text](cases/symptom_heart_attack.txt) | Other condition |
| Stomach infection-like symptoms | [PDF](cases/symptom_stomach_infection.pdf) · [text](cases/symptom_stomach_infection.txt) | Other condition |
| Asthma attack-like symptoms | [PDF](cases/symptom_asthma_attack.pdf) · [text](cases/symptom_asthma_attack.txt) | Other acute respiratory infection |

The PDF and text inputs gave the same classifier features and votes for each case. The asthma example shows that the model can place symptoms in a respiratory group even when the scenario depicts a different cause. These are fictional classroom inputs. In real life, persistent chest pressure or severe difficulty breathing warrants urgent medical help. [American Heart Association](https://www.heart.org/en/health-topics/heart-attack/warning-signs-of-a-heart-attacK), [NHLBI](https://www.nhlbi.nih.gov/health/asthma/attacks)

## Ten more cases

| Fictional scenario | Inputs | Observed ensemble output | What to show |
|---|---|---|---|
| Winter bus commute | [PDF](cases/symptom_flu_winter_bus_commute.pdf) · [text](cases/symptom_flu_winter_bus_commute.txt) | Influenza | Sudden symptoms and unanimous flu vote. |
| Bakery night shift | [PDF](cases/symptom_flu_bakery_night_shift.pdf) · [text](cases/symptom_flu_bakery_night_shift.txt) | Influenza | Unanimous flu vote with overnight symptoms. |
| Hostel roommates | [PDF](cases/symptom_flu_hostel_roommates.pdf) · [text](cases/symptom_flu_hostel_roommates.txt) | Influenza | The app tags the brother’s symptoms as belonging to someone else. |
| Rainy match weekend | [PDF](cases/symptom_flu_rainy_match_weekend.pdf) · [text](cases/symptom_flu_rainy_match_weekend.txt) | Influenza | Unanimous flu vote with sore throat and a different timeline. |
| Choir rehearsal | [PDF](cases/symptom_choir_rehearsal.pdf) · [text](cases/symptom_choir_rehearsal.txt) | Other acute respiratory infection | The app recognizes “no fever” as negated. |
| Dusty archive | [PDF](cases/symptom_dusty_archive.pdf) · [text](cases/symptom_dusty_archive.txt) | Other condition | SVM votes for the respiratory group. The other two vote for the other condition group. |
| After the food stall | [PDF](cases/symptom_after_food_stall.pdf) · [text](cases/symptom_after_food_stall.txt) | Other condition | Gradient Boosting votes for influenza. The other two vote for the other condition group. |
| Long screen day | [PDF](cases/symptom_long_screen_day.pdf) · [text](cases/symptom_long_screen_day.txt) | Influenza | Unexpected unanimous flu vote based on headache and nausea. |
| One symptom with negated mentions | [PDF](cases/symptom_headache_only.pdf) · [text](cases/symptom_headache_only.txt) | No diagnosis group selected | One supported symptom. The app abstains. |
| Family history and uncertain symptoms | [PDF](cases/symptom_family_story.pdf) · [text](cases/symptom_family_story.txt) | No diagnosis group selected | The app distinguishes the sister’s symptoms, negated symptoms, and uncertain chills. It abstains. |

The saved classifiers produced the same symptom matches and votes for each of these PDF and text pairs. For the Pakistan catalog comparison, start with **Winter bus commute**. For the unexpected influenza result, show **Long screen day** and point out that headache and nausea were the only symptoms used. A model vote is an educational prediction, and the catalog entries are reference examples.

In the [browser app](http://127.0.0.1:8501), open **Clinical governance → Run case** and choose a file in **Sample case** beside **Upload a text PDF**. The selection fills the editable description. **Run seasonal flu example** randomly picks one of **Influenza-like symptoms**, **Bakery night shift**, **Hostel roommates**, **Rainy match weekend**, and **Winter bus commute**. It selects **Both catalogs** and shows the sample name above the results. To repeat that sample, click **Run case**. For the catalog comparison, choose **Country → Pakistan** and **Catalogs to show → Both catalogs**, then click **Run case**. Uploading a PDF fills the description immediately. Review or edit the extracted text before clicking **Run case**. Uploading a different PDF replaces the description. See [CLINICAL_GOVERNANCE_REPORT.md](../CLINICAL_GOVERNANCE_REPORT.md#restart-and-reproduce) if either local service is stopped.

Add any new fictional `.txt` or text-based `.pdf` cases to [cases/](cases/) and click **Refresh samples**. The dropdown shows one file per base name. When a pair exists, it loads the TXT. Both files are still available from the links above.
