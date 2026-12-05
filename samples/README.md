# Fictional symptom cases

Each case comes as a selectable-text PDF and a plain-text prompt. The filenames describe the scenario used to write the symptoms. The model's three output groups are influenza, other acute respiratory infection, and other condition. It can also abstain. Use the influenza case to show the Pakistan catalog comparison. Use the other cases to explain the model's scope and why an output can differ from the filename.

| Fictional scenario | Inputs | Observed ensemble output |
|---|---|---|
| Influenza-like symptoms | [PDF](symptom_influenza.pdf) · [text](symptom_influenza.txt) | Influenza group |
| Heart attack warning signs | [PDF](symptom_heart_attack.pdf) · [text](symptom_heart_attack.txt) | Other condition group |
| Stomach infection-like symptoms | [PDF](symptom_stomach_infection.pdf) · [text](symptom_stomach_infection.txt) | Other condition group |
| Asthma attack-like symptoms | [PDF](symptom_asthma_attack.pdf) · [text](symptom_asthma_attack.txt) | Other acute respiratory infection group |

The PDF and text inputs gave the same classifier features and votes for each case. The asthma example shows that the model can place symptoms in a respiratory group even when the scenario depicts a different cause. These are fictional classroom inputs. In real life, persistent chest pressure or severe difficulty breathing warrants urgent medical help. [American Heart Association](https://www.heart.org/en/health-topics/heart-attack/warning-signs-of-a-heart-attacK), [NHLBI](https://www.nhlbi.nih.gov/health/asthma/attacks)

## Ten more cases

| Fictional scenario | Inputs | Observed ensemble output | What to show |
|---|---|---|---|
| Winter bus commute | [PDF](symptom_flu_winter_bus_commute.pdf) · [text](symptom_flu_winter_bus_commute.txt) | Influenza group | Sudden symptoms and unanimous flu vote. |
| Bakery night shift | [PDF](symptom_flu_bakery_night_shift.pdf) · [text](symptom_flu_bakery_night_shift.txt) | Influenza group | Unanimous flu vote with overnight symptoms. |
| Hostel roommates | [PDF](symptom_flu_hostel_roommates.pdf) · [text](symptom_flu_hostel_roommates.txt) | Influenza group | The app tags the brother’s symptoms as belonging to someone else. |
| Rainy match weekend | [PDF](symptom_flu_rainy_match_weekend.pdf) · [text](symptom_flu_rainy_match_weekend.txt) | Influenza group | Unanimous flu vote with sore throat and a different timeline. |
| Choir rehearsal | [PDF](symptom_choir_rehearsal.pdf) · [text](symptom_choir_rehearsal.txt) | Other acute respiratory infection group | The app recognizes “no fever” as negated. |
| Dusty archive | [PDF](symptom_dusty_archive.pdf) · [text](symptom_dusty_archive.txt) | Other condition group | SVM votes for the respiratory group. The other two vote for the other condition group. |
| After the food stall | [PDF](symptom_after_food_stall.pdf) · [text](symptom_after_food_stall.txt) | Other condition group | Gradient Boosting votes for influenza. The other two vote for the other condition group. |
| Long screen day | [PDF](symptom_long_screen_day.pdf) · [text](symptom_long_screen_day.txt) | Influenza group | Unexpected unanimous flu vote based on headache and nausea. |
| One symptom with negated mentions | [PDF](symptom_headache_only.pdf) · [text](symptom_headache_only.txt) | No diagnosis group selected | One supported symptom. The app abstains. |
| Family history and uncertain symptoms | [PDF](symptom_family_story.pdf) · [text](symptom_family_story.txt) | No diagnosis group selected | The app distinguishes the sister’s symptoms, negated symptoms, and uncertain chills. It abstains. |

The saved classifiers produced the same symptom matches and votes for each of these PDF and text pairs. For the Pakistan catalog comparison, start with **Winter bus commute**. For the unexpected influenza result, show **Long screen day** and point out that headache and nausea were the only symptoms used. A model vote is an educational prediction, and the catalog entries are reference examples.

Open the [browser app](http://127.0.0.1:8501), paste the contents of a text file or upload its matching PDF, choose **Country → PK** and **Catalog mode → both**, and click **Run case**. Uploading a PDF fills the description immediately. Review or edit the extracted text before clicking **Run case**. Uploading a different PDF replaces the description. See [REPORT.md](../REPORT.md#restart-and-reproduce) if either local service is stopped.
