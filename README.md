# MIMIC Multimodal Research: ECG and Chest X-ray Features for Acute Heart Failure
 
This project prepares a multimodal emergency department (ED) dataset for acute heart failure (AHF) research. It links clinical data, 12-lead ECGs and chest X-rays (CXRs) from the MIMIC databases, then uses pretrained deep learning models to turn each ECG and CXR into diagnostic scores.
 
The result is three row-aligned tables covering 21,231 ED stays, ready to be joined for multimodal modeling.
 
> **Research use only.** The model scores are uncalibrated and are not clinical diagnoses.
 
> **Restricted data.** Do not commit or share patient-level MIMIC files, including derived tables and notebook outputs. See [Data access](#data-access).
 
## Pipeline
 
```text
Cohort CSV (one row per ED stay)
        |
        v
1. Download ECG waveforms and CXR DICOMs from PhysioNet
        |
        +--> 2. ECG: train 1D ResNet on PTB-XL, score MIMIC ECGs
        |         |
        |         +--> 3. Recover scores for ECGs that failed
        |
        +--> 4. CXR: score images with pretrained DenseNet121
        |
        v
Clinical + ECG + CXR tables, joined by study ID
```
 
The repository covers data download and feature extraction. It does not yet include the code that built the cohort or a multimodal fusion model.
 
## Repository structure
 
```text
.
├── data/        # Local only: patient-level files, not for version control
│   ├── mimic_ahf_multimodal_cohort.csv
│   ├── ecg_diagnostic_all.csv
│   └── cxr_diagnostic_probabilities.csv
├── scripts/
│   ├── Research_Project_ECG_CXR_Downloads_v1.ipynb
│   ├── PTBXL_MIMIC_Diagnostic_Subclasses.ipynb
│   ├── PTBXL_MIMIC_Recover_All_ECG_Scores.ipynb
│   └── MIMIC_CXR_DenseNet121_Diagnostic_Features.ipynb
└── README.md
```
 
## Cohort
 
Every stay has one linked ECG and one linked CXR.
 
| Characteristic | Value |
|---|---|
| ED stays | 21,231 |
| Unique patients | 15,070 |
| AHF-positive stays (`is_ahf = 1`) | 2,918 (13.7%) |
| Median age | 59 years |
| Female / male stays | 11,218 / 10,013 |
| Median time to ECG | 12 minutes |
| Median time to CXR | 89 minutes |
 
## Data files
 
### `mimic_ahf_multimodal_cohort.csv` (49 columns)
 
| Group | Columns |
|---|---|
| Identifiers | `subject_id`, `hadm_id`, `stay_id`, `ecg_study_id`, `cxr_study_id`, `cxr_dicom_id` |
| Demographics and triage | `age`, `gender`, `esi_level`, `chiefcomplaint` |
| Vital signs | `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp` |
| History flags | `hx_hf`, `hx_mi`, `hx_cad`, `hx_af`, `hx_htn`, `hx_dm`, `hx_copd` |
| First lab values | `lab_*_first` for BNP, troponin, creatinine, lactate, hemoglobin, bilirubin, AST, ALT and alkaline phosphatase |
| Timing | `ecg_time`, `cxr_time`, `lab_*_time`, `minutes_to_*` |
| Availability | `has_ecg`, `has_cxr` (always 1 in this cohort) |
| Label | `is_ahf` |
 
### `ecg_diagnostic_all.csv` (28 columns)
 
Contains 23 sigmoid scores per ECG: `NORM` plus 22 abnormal PTB-XL diagnostic subclasses, such as `AMI`, `LVH`, `CLBBB` and `STTC`. The `score_status` column records how each score was produced:
 
| `score_status` | ECGs | Meaning |
|---|---|---|
| `original` | 20,948 | Scored by the main notebook |
| `repaired` | 172 | Scored after repairs, such as filling brief gaps or reconstructing limb leads |
| `partial_review` | 111 | Scored from incomplete, masked input; review separately |
 
### `cxr_diagnostic_probabilities.csv` (28 columns)
 
Contains 18 image-level sigmoid scores prefixed with `CXR_`. The most relevant to AHF include `CXR_edema`, `CXR_cardiomegaly` and `CXR_effusion`.
 
## Models
 
| | ECG | CXR |
|---|---|---|
| Model | Custom 1D ResNet (`ECGResNet_v1`) | TorchXRayVision DenseNet121 (`densenet121-res224-all`) |
| Pretraining | Trained here on PTB-XL 1.0.3 | Public multi-dataset weights |
| Input | 12 leads, 10 seconds, 0.5–45 Hz bandpass, resampled to 100 Hz | DICOM, center-cropped and resized to 224 × 224 |
| Scores | 23 | 18 |
| Embedding size | 512 | 1,024 |
 
Both models are frozen when applied to MIMIC. The ECG model uses PTB-XL folds 1–8 for training, 9 for validation and 10 for testing. Embeddings are written to Google Drive by the notebooks.
 
## Getting started
 
### Requirements
 
- A Google account with Colab and enough Drive space for the ECG and CXR files
- A GPU runtime (recommended)
- PhysioNet access to the restricted datasets
- The cohort CSV, `mimic_ahf_multimodal_cohort.csv`
 
The notebooks install the packages that Colab lacks: `wfdb`, `boto3`, `physionet`, `torchxrayvision`, `pydicom` and the `pylibjpeg` plugins.
 
Confirm that your data use agreement and institution allow you to store MIMIC data in Google Drive and Colab before you start.
 
### Run the notebooks
 
Run them in this order. Notebook 4 depends only on notebook 1.
 
1. **`Research_Project_ECG_CXR_Downloads_v1.ipynb`**: mounts Drive, asks for the cohort CSV on the first run, then downloads the ECGs and CXRs. Sign in to PhysioNet when prompted.
2. **`PTBXL_MIMIC_Diagnostic_Subclasses.ipynb`**: downloads PTB-XL and trains the ECG model, or reuses a saved checkpoint, then scores the MIMIC ECGs.
3. **`PTBXL_MIMIC_Recover_All_ECG_Scores.ipynb`**: retries only the ECGs that failed in step 2 and leaves existing scores unchanged. `EXPECTED_RUN` names the original run.
4. **`MIMIC_CXR_DenseNet121_Diagnostic_Features.ipynb`**: scores the CXRs and exports scores, embeddings and errors.
 
Downloads and inference save their progress, so an interrupted notebook can be rerun to resume.
 
By default, files are stored in `MyDrive/MIMIC_IV_ECG` and `MyDrive/MIMIC_CXR`. Change the path variables at the top of each notebook to use other folders.
 
### Join the tables
 
```python
import pandas as pd
 
cohort = pd.read_csv("data/mimic_ahf_multimodal_cohort.csv")
ecg = pd.read_csv("data/ecg_diagnostic_all.csv").drop(columns="original_row")
cxr = pd.read_csv("data/cxr_diagnostic_probabilities.csv").drop(columns="original_row")
 
df = (
    cohort
    .merge(ecg, on=["subject_id", "ecg_study_id"], validate="one_to_one")
    .merge(cxr, on=["subject_id", "cxr_study_id", "cxr_dicom_id"], validate="one_to_one")
)
 
assert len(df) == 21_231
```
 
**Do not join on `original_row`.** It starts at 1 in the ECG file and 2 in the CXR file, so the same number refers to different stays.
 
## Before modeling
 
- **Split by patient.** Some patients have several stays. Group by `subject_id` so that no patient appears in both training and test sets.
- **Check timing.** Some ECGs, CXRs and labs were taken many hours after the reference time. Keep only data available at your chosen prediction time.
- **Clean the vital signs.** Some values are implausible, such as an oxygen saturation of 1001 or a diastolic pressure of 9494.
- **Plan for missing labs.** BNP is missing for 73% of stays, troponin for 84%, lactate for 68% and hemoglobin for 99%. Missingness may itself reflect clinical decisions.
- **Do not use `hadm_id` as a feature.** It is missing for 37% of AHF-negative stays but only one AHF-positive stay, so its presence leaks information about the label.
- **Account for pretraining overlap.** The CXR model's pretraining data includes MIMIC-CXR, which can make results look better than they would on new data.
- **Validate the scores.** Check transfer and calibration on MIMIC labels before treating any score as a probability.
 
## Data access
 
| Dataset | Used for | Access |
|---|---|---|
| MIMIC-IV clinical and ED data | Cohort, vital signs, labs, label | Credentialed |
| [MIMIC-CXR 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/) | Chest X-rays | Credentialed |
| [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/) | ECG waveforms | Open (ODbL 1.0) |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | ECG model training | Open |
 
Credentialed datasets require a PhysioNet account, the required training and a signed data use agreement. Each user must obtain access directly from PhysioNet.
 
Keep `data/` out of version control, and clear notebook outputs before committing, because they can display patient-level rows.
 
## Citation
 
If you use this work, cite the source datasets and models:
 
- Johnson, A., et al. (2024). *MIMIC-CXR Database* (version 2.1.0). PhysioNet. https://doi.org/10.13026/4jqj-jw95
- Gow, B., et al. (2023). *MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset* (version 1.0). PhysioNet. https://doi.org/10.13026/4nqg-sb35
- MIMIC-IV and MIMIC-IV-ED: use the citations on the PhysioNet pages for the versions you used.
- PTB-XL: use the citation on the [PTB-XL page](https://physionet.org/content/ptb-xl/1.0.3/).
- TorchXRayVision: use the citation in the [project repository](https://github.com/mlmed/torchxrayvision).
 
