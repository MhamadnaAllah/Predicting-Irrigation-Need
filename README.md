# 🌱 Predicting Irrigation Need (Kaggle Playground Series S6E4)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.16%2B-orange.svg?logo=tensorflow)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-blue.svg?logo=scikit-learn)](https://scikit-learn.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20Series%20S6E4-20BEFF.svg?logo=kaggle)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning and Deep Learning system designed to predict agricultural **Irrigation Need** (`Low`, `Medium`, `High`) based on meteorological conditions, soil physics, crop phenology, and historic water management data. Developed for the **Kaggle Playground Series (Season 6, Episode 4)** competition on a tabular dataset of over **630,000+ agricultural field records**.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Key Highlights](#-key-highlights)
- [Repository Structure](#-repository-structure)
- [Dataset Overview](#-dataset-overview)
- [Agronomic Feature Engineering](#-agronomic-feature-engineering)
- [Multicollinearity Pruning (VIF)](#-multicollinearity-pruning-vif)
- [Data Preprocessing Pipeline](#-data-preprocessing-pipeline)
  - [Outlier Winsorization](#1-custom-winsorization-transformer)
  - [Power Transformation](#2-numerical-transformation)
  - [High-Cardinality Target Encoding](#3-categorical-target-encoding)
  - [Class Imbalance Resolution (SMOTE-Tomek)](#4-hybrid-imbalance-resampling)
- [Model Architecture & Hyperparameter Tuning](#-model-architecture--hyperparameter-tuning)
- [Installation & Requirements](#-installation--requirements)
- [How to Run](#-how-to-run)
- [Outputs & Artifacts](#-outputs--artifacts)
- [Future Enhancements](#-future-enhancements)
- [License](#-license)

---

## 🌾 Overview

Optimizing freshwater allocation in agriculture is crucial for combating global water scarcity while sustaining crop yields. This project develops an intelligent decision-support model that classifies field-level irrigation demand into three distinct categories:
- **`Low` (0)**: Soil moisture and recent precipitation satisfy current crop transpiration requirements.
- **`Medium` (1)**: Moderate moisture depletion or impending stress necessitating timely supplemental water.
- **`High` (2)**: Severe soil moisture deficit or critical crop growth vulnerability demanding immediate heavy irrigation.

The modeling pipeline combines **rigorous agro-hydrological domain engineering**, **statistical multicollinearity pruning**, **outlier clipping**, **power transformations**, **imbalanced class resampling**, and a **deep multi-layer perceptron (DNN)** optimized via Keras Tuner.

```mermaid
flowchart LR
    A["Raw Data\n(630k+ Rows)"] --> B["Agronomic\nFeature Engineering\n(25+ New Features)"]
    B --> C["Automated VIF\nMulticollinearity Pruning"]
    C --> D["Custom Winsorizer\n& Yeo-Johnson Transform"]
    D --> E["Target Encoding\n(Categoricals)"]
    E --> F["SMOTE-Tomek\nResampling"]
    F --> G["Deep Neural Network\n(AdamW + KerasTuner)"]
    G --> H["Class Predictions\n(Low, Medium, High)"]
```

---

## 🚀 Key Highlights

1. **Domain-Centric Feature Synthesis (25+ Agronomic Metrics)**:
   - Formulated empirical physical indices covering **atmospheric demand** (Evapotranspiration, Vapor Pressure Deficit, Desiccation Index), **soil hydrology** (Field Capacity, Wilting Point, Plant Available Water, Moisture Deficit), and **salinity/thermal stress** (Effective Salt Concentration, Thermal Salinity Toxicity).
2. **Automated Multicollinearity Cleaning (VIF)**:
   - Implemented an iterative Variance Inflation Factor (`auto_vif_cleaner`) algorithm that recursively prunes collinear features exceeding a variance threshold ($\text{VIF} > 50$), eliminating redundant predictors and stabilizing gradient updates.
3. **Robust Preprocessing & Gradient Protection**:
   - Custom `Winsorizer` transformer capping extreme 1st and 99th percentiles to shield neural networks against exploding gradients.
   - Yeo-Johnson `PowerTransformer` mapping skewed distributions into Gaussian curves.
   - Smoothed `TargetEncoder` for high-cardinality interaction features.
4. **Targeted Class Resampling (SMOTE-Tomek)**:
   - Resolved acute minority class imbalance (`High` irrigation need) through targeted synthetic oversampling combined with Tomek link cleaning, ensuring sharp classification decision boundaries.
5. **Deep Learning Architecture with AdamW**:
   - Deep feedforward neural network utilizing Batch Normalization, Dropout, LeakyReLU activations, and decoupled weight decay optimization (`AdamW`).
   - Hyperparameter exploration integrated via `KerasTuner` (`GridSearch`) and dynamic learning rate scheduling (`ReduceLROnPlateau`).

---

## 📁 Repository Structure

```text
Predicting-Irrigation-Need/
├── irrigation-need.ipynb       # Complete Jupyter notebook containing EDA, feature engineering, and model training
├── README.md                   # Project documentation and architectural overview
└── requirements.txt            # Python dependencies and version specifications
```

---

## 📊 Dataset Overview

The training dataset originates from **Kaggle Playground Series Season 6 Episode 4** (`playground-series-s6e4`), comprising **630,000 samples** with zero missing values across 20 input attributes:

| Feature Name | Data Type | Description & Unit |
| :--- | :--- | :--- |
| `id` | Integer | Unique sample identifier |
| `Soil_Type` | Categorical | Soil classification (`Clay`, `Loamy`, `Silt`, `Sandy`) |
| `Soil_pH` | Continuous | Acidity/alkalinity measurement ($0 - 14$) |
| `Soil_Moisture` | Continuous | Volumetric water content percentage ($\%$) |
| `Organic_Carbon` | Continuous | Soil organic matter concentration ($\%$) |
| `Electrical_Conductivity` | Continuous | Salinity proxy in decisiemens per meter ($\text{dS/m}$) |
| `Temperature_C` | Continuous | Ambient air temperature ($^\circ\text{C}$) |
| `Humidity` | Continuous | Ambient relative humidity ($\%$) |
| `Rainfall_mm` | Continuous | Cumulative precipitation received ($\text{mm}$) |
| `Sunlight_Hours` | Continuous | Daily sunshine duration ($\text{hours/day}$) |
| `Wind_Speed_kmh` | Continuous | Average wind speed ($\text{km/h}$) |
| `Crop_Type` | Categorical | Crop variety planted |
| `Crop_Growth_Stage` | Categorical / Ordinal | Phenological stage (`Sowing`: 1, `Vegetative`: 2, `Flowering`: 3, `Harvest`: 4) |
| `Season` | Categorical | Growing season (`Kharif`, `Rabi`, `Summer`, etc.) |
| `Irrigation_Type` | Categorical | Delivery method (`Drip`, `Sprinkler`, `Center Pivot`, `Flood`, `Furrow`) |
| `Water_Source` | Categorical | Water supply source (`Groundwater`, `Canal`, `River`, `Rainwater`) |
| `Field_Area_hectare` | Continuous | Farm acreage ($\text{hectares}$) |
| `Mulching_Used` | Binary | Surface covering indicator (`Yes`: 1, `No`: 0) |
| `Previous_Irrigation_mm` | Continuous | Prior artificial water application ($\text{mm}$) |
| `Region` | Categorical | Geographical agricultural territory |
| **`Irrigation_Need`** | **Target (Categorical)** | **Ground truth target: `Low` (0), `Medium` (1), `High` (2)** |

---

## 🔬 Agronomic Feature Engineering

To give the neural network physiological and physical priors, 25+ domain features were engineered across 5 core agronomic pillars:

### 1. Atmospheric & Evaporative Dynamics
- **Evapotranspiration (ET Proxy)**:
  $$\text{ET} = \frac{\text{Temperature\_C} \times \text{Wind\_Speed\_kmh} \times \text{Sunlight\_Hours}}{\text{Humidity} + 1}$$
- **Vapor Pressure Deficit Proxy (VPD)**:
  $$\text{VPD} = \frac{\text{Temperature\_C}}{\text{Humidity} + 1}$$
- **Mulch-Adjusted ET**:
  $$\text{ET}_{\text{mulch}} = \text{ET} \times (0.7 \text{ if Mulching}=1 \text{ else } 1.0)$$
- **Photothermal Quotient (PTQ)**:
  $$\text{PTQ} = \frac{\text{Sunlight\_Hours}}{\text{Temperature\_C} - 10}$$
- **Canopy Solar Load & Heat Stress**:
  $$\text{Solar\_Load} = \text{Temperature\_C} \times \text{Sunlight\_Hours}, \quad \text{Temp\_Stress} = (\text{Temperature\_C} - 25)^2$$

### 2. Soil Moisture & Hydraulic Retention
- **Soil Field Capacity ($FC$) & Permanent Wilting Point ($PWP$)**:
  Mapped according to soil texture classifications:
  - *Clay*: $FC = 45\%$, $PWP = 20\%$, Retention = $0.90$
  - *Loam*: $FC = 35\%$, $PWP = 12\%$, Retention = $0.70$
  - *Silt*: $FC = 30\%$, $PWP = 10\%$, Retention = $0.60$
  - *Sand*: $FC = 15\%$, $PWP = 5\%$, Retention = $0.30$
- **Plant Available Water (PAW)**:
  $$\text{PAW} = \text{Soil\_Moisture} - PWP$$
- **Absolute Moisture Deficit**:
  $$\text{Deficit} = \max(0, FC - \text{Soil\_Moisture})$$
- **Atmospheric Water Tension**:
  $$\text{Water\_Tension} = \frac{\text{Vapor\_Pressure\_Deficit}}{\text{PAW} + 10^{-5}}$$
- **Soil Baking Index**:
  $$\text{Baking\_Index} = \frac{\text{Temperature\_C}}{\text{Soil\_Moisture} + 10^{-5}}$$

### 3. Water Balance & Delivery Efficiency
- **Irrigation Efficiency Weighting**:
  Adjusts previous application depth by system efficiency ($\eta_{\text{Drip}}=0.90, \eta_{\text{Center Pivot}}=0.85, \eta_{\text{Sprinkler}}=0.75, \eta_{\text{Furrow}}=0.65, \eta_{\text{Flood}}=0.60$):
  $$\text{Effective\_Prev\_Irrig} = \text{Previous\_Irrigation\_mm} \times \eta_{\text{irrigation}}$$
- **Irrigation Intensity per Hectare**:
  $$\text{Intensity} = \frac{\text{Effective\_Prev\_Irrig}}{\text{Field\_Area\_hectare} + 10^{-5}}$$
- **Net Water Flux**:
  $$\text{Net\_Flux} = \text{Rainfall\_mm} - \text{ET}_{\text{mulch}}$$
- **Rain Reliance Ratio**:
  $$\text{Reliance} = \frac{\text{Rainfall\_mm}}{\text{Rainfall\_mm} + \text{Previous\_Irrigation\_mm}}$$

### 4. Soil Chemical & Osmotic Stress
- **Effective Salt Concentration**:
  $$\text{Salt\_Conc} = \text{Electrical\_Conductivity} \times \left(\frac{100}{\text{Soil\_Moisture} + 1}\right)$$
- **Thermo-Salinity Toxicity**:
  $$\text{Toxicity} = \text{Electrical\_Conductivity} \times \text{Temperature\_C}$$
- **Salinity Stress Ratio**:
  $$\text{Salinity\_Ratio} = \frac{\text{Electrical\_Conductivity}}{\text{Soil\_pH}}$$
- **pH Optimal Deviation**:
  $$\text{pH\_Stress} = |\text{Soil\_pH} - 6.5|$$

### 5. Crop Phenology & Interaction Encodings
- **Critical Stage Vulnerability**:
  - `Flowering`, `Fruiting`, `Reproductive`, `Grain filling` $\to 3$
  - `Vegetative`, `Seedling`, `Tillering` $\to 2$
  - `Maturity`, `Harvesting`, `Ripening` $\to 1$
- **Regional Rainfall Deviation**:
  $$\Delta \text{Rain}_{\text{regional}} = \text{Rainfall\_mm} - \mu_{\text{Region}}(\text{Rainfall\_mm})$$
- **High-Order Interactions**:
  `Crop_Type + Crop_Growth_Stage`, `Crop_Type + Soil_Type`, `Irrigation_Type + Water_Source`, and `Region + Season`.

---

## 🧹 Multicollinearity Pruning (VIF)

Because several engineered metrics are mathematically correlated (e.g., rainfall, total water, and soil moisture components), an automated iterative Variance Inflation Factor engine (`auto_vif_cleaner`) was deployed:

```python
def auto_vif_cleaner(df, threshold=50.0):
    calc_df = df.select_dtypes(include=['number']).dropna().copy()
    while True:
        vif_scores = [variance_inflation_factor(calc_df.values, i) for i in range(calc_df.shape[1])]
        max_vif = max(vif_scores)
        worst_feature = calc_df.columns[vif_scores.index(max_vif)]
        if max_vif <= threshold:
            break
        print(f"Dropping '{worst_feature}' (VIF: {max_vif:.2f})")
        calc_df = calc_df.drop(columns=[worst_feature])
    return calc_df.columns.tolist()
```

Features exhibiting severe collinearity ($\text{VIF} = \infty$) such as raw `Soil_Moisture`, `Rainfall_mm`, `Wind_Speed_kmh`, `Evapotranspiration`, and `Evaporation_Proxy` were safely dropped in favor of composite, normalized deficit indices.

---

## ⚙️ Data Preprocessing Pipeline

The final preprocessing pipeline combines custom transformers and Scikit-Learn `ColumnTransformer`:

### 1. Custom Winsorization Transformer
```python
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.lower_bounds_ = X_df.quantile(self.lower_quantile)
        self.upper_bounds_ = X_df.quantile(self.upper_quantile)
        return self
    def transform(self, X):
        X_df = pd.DataFrame(X)
        return X_df.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1).values
```

### 2. Numerical Transformation
- **Imputation**: Median imputation (`SimpleImputer(strategy='median')`)
- **Outlier Capping**: `Winsorizer(lower_quantile=0.01, upper_quantile=0.99)`
- **Distribution Normalization**: Yeo-Johnson `PowerTransformer(method='yeo-johnson')` to stabilize variance across orders of magnitude.

### 3. Categorical Target Encoding
- High-cardinality nominal features and interaction terms are transformed using `category_encoders.TargetEncoder(smoothing=10)`, preventing high-dimensional one-hot sparsity while preserving class relationship density.

### 4. Hybrid Imbalance Resampling
To balance representations across classes:
```python
custom_strategy = {
    0: 369917, # Class 'Low'
    1: 239074, # Class 'Medium'
    2: 100000  # Class 'High' (Oversampled)
}
custom_smote_tomek = SMOTETomek(
    sampling_strategy=custom_strategy,
    random_state=42,
    n_jobs=-1
)
```
- **SMOTE**: Generates synthetic feature interpolations for the rare `High` demand class.
- **Tomek Links**: Identifies and removes ambiguous borderline instances between classes to clean decision boundaries.

---

## 🧠 Model Architecture & Hyperparameter Tuning

The primary predictive model is a **Deep Multi-Layer Perceptron (MLP)** constructed in Keras/TensorFlow.

```
Input Features (Normalized & Encoded)
       │
       ▼
┌──────────────────────────────────────────────┐
│ Dense Block 1: 512-1024 Units (LeakyReLU)   │
│ Batch Normalization ──► Dropout (0.3)        │
└──────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────┐
│ Dense Block 2: 256-512 Units (LeakyReLU)    │
│ Batch Normalization ──► Dropout (0.3)        │
└──────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────┐
│ Dense Block 3: 128-256 Units (LeakyReLU)    │
│ Dense Layer: 64 Units (LeakyReLU)            │
│ Batch Normalization ──► Dropout (0.1)        │
└──────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────┐
│ Dense Block 4: 32 Units ──► 16 Units         │
│ Batch Normalization ──► Dropout (0.1)        │
└──────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────┐
│ Output Layer: 3 Units (Softmax)              │
│ Classes: [0: Low, 1: Medium, 2: High]        │
└──────────────────────────────────────────────┘
```

### Hyperparameter Search with Keras Tuner
- **Optimizer**: `AdamW` with dynamic weight decay (`0.01`) and tuned learning rates: $[10^{-4}, 8 \times 10^{-4}, 10^{-3}, 3.1 \times 10^{-3}]$.
- **Loss Function**: `sparse_categorical_crossentropy`
- **Evaluation Metric**: `accuracy` / `balanced_accuracy_score`
- **Tuning Strategy**: `GridSearch` across 70 trials optimizing `val_loss`.
- **Training Callbacks**:
  - `EarlyStopping(monitor='val_loss', patience=100, restore_best_weights=True)`
  - `ReduceLROnPlateau(monitor='val_loss', factor=0.99, patience=50, min_lr=1e-6)`
  - `ModelCheckpoint('best_irrigation_dl_model.keras', save_best_only=True)`

---

## 💻 Installation & Requirements

### Prerequisites
- Python 3.10, 3.11, or 3.12
- CUDA-enabled GPU (recommended for Deep Learning training on 630k+ records)

### 1. Clone the Repository
```bash
git clone https://github.com/MhamadnaAllah/Predicting-Irrigation-Need.git
cd Predicting-Irrigation-Need
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 How to Run

1. **Obtain Data**:
   Download the competition data from Kaggle ([Playground Series s6e4](https://www.kaggle.com/competitions/playground-series-s6e4)) and place `train.csv` and `test.csv` in your working directory or adjust the file paths in the notebook.

2. **Execute the Notebook**:
   Launch Jupyter Lab or Jupyter Notebook:
   ```bash
   jupyter notebook irrigation-need.ipynb
   ```
   Execute the cells sequentially:
   - **Data Ingestion & Integrity Checks**
   - **Feature Engineering Block**
   - **VIF Pruning & Correlation Heatmaps**
   - **Sklearn Pipeline Construction (`master_data_pipeline`)**
   - **SMOTE-Tomek Class Resampling**
   - **Model Training & Keras Tuning**
   - **Test Set Inference & Submission Generation**

---

## 📤 Outputs & Artifacts

| Artifact Name | Description |
| :--- | :--- |
| `correlations.png` | Spearman correlation matrix visualization across numeric attributes |
| `master_preprocessor.pkl` | Serialized Scikit-Learn data transformer pipeline (`joblib`) |
| `best_irrigation_dl_model.keras` | Exported optimal TensorFlow/Keras neural network weights |
| `final_predictions.csv` | Kaggle submission file formatted with `id` and predicted `Irrigation_Need` |

---

## 🔮 Future Enhancements

- [ ] **Gradient Boosted Ensembles**: Train and ensemble `XGBoost`, `LightGBM`, and `CatBoost` with the neural network predictions via Stacking or Soft-Voting.
- [ ] **TabNet Architecture**: Benchmark self-attentive tabular neural networks (`TabNet`) against standard Dense MLPs.
- [ ] **Stratified K-Fold Cross Validation**: Implement 5-fold cross-validation out-of-fold blending to maximize test set generalization and stability.
- [ ] **Feature Importance via SHAP**: Compute TreeSHAP and KernelSHAP values to identify the most influential agronomic drivers across different regions.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE) - feel free to use, modify, and distribute for educational, research, and commercial purposes.
