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
