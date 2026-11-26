# Smart Building Room Occupancy Detection
### Module 3 ML Project — End-to-End Machine Learning Pipeline, Cross-Validation & Error Analysis

An end-to-end supervised classification project built on the **UCI Room Occupancy Detection Dataset (#357)** to automate smart-building HVAC (heating, ventilation, and air conditioning) and lighting control using indoor environmental sensor fusion.

---

## 1. Problem Statement

> **Predict** whether an office room is currently **occupied (`1`) or unoccupied (`0`)** **for** **smart building automation systems and facility managers** **using** **real-time indoor environmental sensor measurements (`Temperature`, `Humidity`, `Light`, `CO2`, `HumidityRatio`) and temporal context (`DayPeriod`, `DayType`)**, **so that** **automated HVAC and lighting controllers** **can** **dynamically power down or throttle climate control and lighting in empty rooms without compromising occupant comfort—reducing commercial building energy waste by 20%–40%**.

---

## 2. Dataset Summary

* **Source:** [UCI Machine Learning Repository — Occupancy Detection Dataset (#357)](https://archive.ics.uci.edu/dataset/357/occupancy+detection) ([GitHub Mirror](https://github.com/LuisM78/Occupancy-detection-data)) by Luis M. Candanedo & Véronique Feldheim (*Energy and Buildings*, Vol. 112, 2016).
* **Size & Span:** **20,560 observations** recorded at ~1-minute intervals between **February 2 and February 18, 2015** across three chronological sensor logs:
  * `datatest.txt` (`2,665` rows: Feb 2 – Feb 4, 2015)
  * `datatraining.txt` (`8,143` rows: Feb 4 – Feb 10, 2015)
  * `datatest2.txt` (`9,752` rows: Feb 11 – Feb 18, 2015)
* **Data Quality:** `0` missing values across all columns and `0` duplicate timestamps.
* **Target Distribution (`Occupancy`):**
  * `0` (**Unoccupied**): `15,810` rows (**76.90%**)
  * `1` (**Occupied**): `4,750` rows (**23.10%**)

| Feature | Type | Unit / Categories | Role in Model |
| :--- | :--- | :--- | :--- |
| `Temperature` | Numeric | `°C` (`19.0 – 24.4`) | Captures occupant & equipment heat gain (`r = 0.56`) |
| `Humidity` | Numeric | `%` (`16.7 – 39.5`) | Relative indoor air humidity (`r = 0.05`) |
| `Light` | Numeric | `Lux` (`0 – 1,697`) | Primary indoor illumination signal (`r = 0.91`) |
| `CO2` | Numeric | `ppm` (`412 – 2,076`) | Exhaled carbon dioxide accumulation (`r = 0.50`) |
| `HumidityRatio` | Numeric | `kg/kg` (`0.0027 – 0.0065`) | Derived moisture ratio (`r = 0.26`, collinear with `Humidity` at `r = 0.93`) |
| `DayPeriod` *(Engineered)* | Categorical | `Morning`, `Afternoon`, `Evening`, `Night` | Captures daily office work rhythm without memorizing dates |
| `DayType` *(Engineered)* | Categorical | `Weekday`, `Weekend` | Distinguishes active workdays (`32.1%` occupied) from weekends (`0%`) |

---

## 3. Methodology & Leak-Free Pipeline

1. **Stratified 80/20 Train/Test Split (`random_state=42`):**
   * `X_train`: `16,448` rows (`23.10%` occupied) | `X_test`: `4,112` unseen rows (`23.10%` occupied).
2. **Preprocessing Inside `ColumnTransformer` + `Pipeline` (Zero Data Leakage):**
   * **Numerical Pipeline:** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`
   * **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")`
   * Bundling preprocessing with each classifier inside `sklearn.pipeline.Pipeline` guarantees that medians, means, standard deviations, and category encodings are learned **strictly on training folds** during cross-validation and test evaluation.

---

## 4. Model Comparison & Test Set Results

### 5-Fold Stratified Cross-Validation (`X_train`, $n = 16,448$)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline (`DummyClassifier`) | `76.90%` | `0.00%` | `0.00%` | `0.0000` | `0.5000` |
| Logistic Regression | `99.05% ± 0.13%` | `96.60%` | `99.42%` | `0.9798` | `0.9950` |
| Decision Tree (`max_depth=5`) | `99.05% ± 0.16%` | `96.69%` | `99.26%` | `0.9796` | `0.9956` |
| K-Nearest Neighbors (`k=5`) | `99.29% ± 0.11%` | `97.90%` | `99.05%` | `0.9847` | `0.9974` |
| **Random Forest (`200` trees — Chosen)** | **`99.28% ± 0.16%`** | **`97.92%`** | **`98.97%`** | **`0.9844`** | **`0.9991`** |

### Held-Out Test Set Evaluation (`X_test`, $n = 4,112$)

* **Chosen Model (`Random Forest Pipeline`):**
  * **Accuracy:** `99.29%` *(+22.40 percentage points over `76.90%` majority baseline; beats `93.31%` single-sensor `Light >= 100` rule)*
  * **Precision:** `97.82%`
  * **Recall:** `99.16%` *(detects `942` of `950` occupied test minutes)*
  * **F1-Score:** `98.48%`
  * **ROC-AUC:** `0.9996`
  * **Confusion Matrix:** `3,141` True Negatives, `942` True Positives, `21` False Positives, `8` False Negatives (`29` total errors out of `4,112` rows).

### Key Error Analysis Findings
* **False Positives (`21` cases):** All occur on weekdays when overhead office lights remain ON (`389–714 Lux`) and exhaled `CO2` (`median 664 ppm`) has not yet dissipated during **lunch breaks (`13:25–13:45`)**, **end-of-day departure (`17:29`)**, or **morning arrival transitions (`08:32–08:57`)**.
* **False Negatives (`8` cases):** Occur during **low-light/daylight-only desk work (`31–318 Lux`)** or **early morning arrival (`07:46`)** before room temperature and `CO2` rise. Lowering the probability threshold to `0.30` lifts Recall to **`99.47%`** (`5` False Negatives).

---

## 5. Repository Structure

```text
Occupancy-Detection-HVAC/
├── Dataset_Occupancy_Detection/
│   ├── datatraining.txt          # UCI sensor log (Feb 4–10, 2015)
│   ├── datatest.txt              # UCI sensor log (Feb 2–4, 2015)
│   └── datatest2.txt             # UCI sensor log (Feb 11–18, 2015)
├── Occupancy_Detection.ipynb     # Executed end-to-end ML notebook with inline charts
├── requirements.txt              # Python package dependencies
├── .gitignore                    # Standard Python & Jupyter ignore rules
└── README.md                     # Project overview, methodology & results
```

---

## 6. Getting Started (Standard Virtual Environment)

### 1. Clone the repository & create a virtual environment
```bash
git clone https://github.com/hatf-JK/Occupancy-Detection-HVAC.git
cd Occupancy-Detection-HVAC
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the notebook
* **JupyterLab / Notebook:**
  ```bash
  jupyter lab Occupancy_Detection.ipynb
  ```
* **VS Code / VS Codium / PyCharm:** Open the `Occupancy_Detection` folder, open `Occupancy_Detection.ipynb`, select the `.venv` Python interpreter (`Python 3.x (.venv)`) in the kernel selector, and click **Run All**.
