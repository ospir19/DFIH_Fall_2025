# CVD Analysis Step-by-Step Guide

A reproducible guide for performing cardiovascular disease prediction analysis using Python and KNIME.

## Prerequisites

- **KNIME Analytics Platform 5.8.0** - [Download here](https://www.knime.com/downloads)
- **Python 3.x** with pandas, matplotlib, seaborn
- **Dataset**: `heart_disease.csv` (10,000 patients, 21 variables)

## Project Structure

```
Project/
├── data/
│   └── heart_disease.csv
├── docs/
│   ├── project_plan.md
│   ├── research_goals.md
│   └── step_by_step_guide.md
├── notebooks/
│   └── eda.ipynb (or eda.py)
├── outputs/
│   └── (generated visualizations and results)
└── workflows/
    ├── eda_analysis.knwf       ← Build this first
    ├── logistic_regression.knwf
    └── random_forest.knwf
```

---

## Phase 1: Exploratory Data Analysis (EDA)

### 1.1 Python EDA

#### Setting Up Your Python Environment

Before running the notebook, set up a virtual environment to manage dependencies.

**Step 1: Open Terminal in VS Code**
- Open VS Code
- Open your Project folder (File → Open Folder)
- Open terminal: View → Terminal (or Ctrl+`)

**Step 2: Create Virtual Environment**

Navigate to the notebooks directory and create a venv:

```bash
cd notebooks
python3 -m venv venv
```

**Step 3: Activate the Virtual Environment**

On macOS/Linux:
```bash
source venv/bin/activate
```

On Windows:
```bash
venv\Scripts\activate
```

You should see `(venv)` at the start of your terminal prompt.

**Step 4: Install Requirements**

```bash
pip install -r requirements.txt
```

This installs:
- **pandas**: Data manipulation
- **matplotlib**: Basic plotting
- **seaborn**: Statistical visualizations
- **jupyter**: Notebook support
- **ipykernel**: Kernel for VS Code

**Step 5: Select the Kernel in VS Code**

1. Open `eda.ipynb` in VS Code
2. Click on "Select Kernel" in the top-right corner (or click the kernel name if one is shown)
3. Choose "Python Environments..."
4. Select the `venv` you just created (should show as `./venv/bin/python` or similar)

If you don't see it, click "Enter interpreter path..." and browse to:
- macOS/Linux: `notebooks/venv/bin/python`
- Windows: `notebooks/venv/Scripts/python.exe`

**Step 6: Run the Notebook**

- Run cells one at a time with **Shift+Enter**
- Or run all cells: Run → Run All Cells

---

#### Python EDA Notebook Contents

The notebook (`notebooks/eda.ipynb`) contains these sections:

| Section | Python Code | KNIME Equivalent |
|---------|-------------|------------------|
| Load Data | `pd.read_csv()` | CSV Reader |
| Summary Stats | `df.describe()` | Statistics node |
| Missing Values | `df.isnull().sum()` + check for '?' | Statistics + Value Counter |
| Class Balance | `value_counts()` | Value Counter |
| Correlation Matrix | `df.corr()` + heatmap | Linear Correlation |
| Histograms | `plt.hist()` in grid | Histogram nodes |

#### Important Lesson: Two Types of Missing Values

When analyzing missing data in Python, remember that `df.isnull()` only catches NaN/None values. Categorical columns often encode missing data as strings like:
- `'?'`
- `'NA'` or `'N/A'`
- `'Unknown'`
- Empty strings `''`

**Always check for both:**
```python
# NaN missing values
nan_total = df.isnull().sum().sum()

# String-encoded missing values (e.g., '?')
for col in df.select_dtypes(include=['object']).columns:
    question_marks = (df[col] == '?').sum()
```

In KNIME, the Value Counter node reveals these missing values when you examine categorical columns - which is how we discovered the additional missing values.

#### Critical Lesson: The "None" String Gotcha

When comparing KNIME and Python results, we discovered a major discrepancy:
- **KNIME found**: ~89 missing values
- **Python found**: 3,054 missing values (initially)

**What happened?**

The `Alcohol Consumption` column contains `"None"` as a valid category (meaning no alcohol consumption). But pandas by default treats the string "None" as a null value!

```bash
# Checking the raw CSV revealed:
cut -d',' -f13 data/heart_disease.csv | sort | uniq -c
# 2554 None    ← valid category, not missing!
# 2500 Medium
# 2488 Low
# 2426 High
#   32         ← actually empty
```

**The fix:**
```python
df = pd.read_csv('file.csv', keep_default_na=False, na_values=[''])
```

**Key takeaways:**
1. KNIME was correct - it treated "None" as a literal string
2. Always verify missing value counts make sense
3. Using multiple tools (KNIME + Python) helps catch data interpretation issues
4. Know your data before trusting default settings

**Bonus features in Python:**
- Correlation heatmap with color coding (easier to read than KNIME's number grid)
- All 6 histograms displayed in one figure
- Code to save figures to `outputs/` folder for your paper

---

### 1.2 KNIME EDA

We'll create a dedicated EDA workflow before touching the modeling workflows.

#### Step 1: Create the EDA Workflow

1. Open KNIME Analytics Platform 5.8.0
2. Go to **File → New → New KNIME Workflow**
3. Name it `eda_analysis`
4. Save it to your `workflows/` folder
5. Click **Finish**

**Why a separate workflow?** EDA informs your modeling decisions. Keeping it separate keeps your project organized and lets you reference findings later.

---

#### Step 2: CSV Reader Node (Load Data)

1. In the **Node Repository** panel (left side), search for `CSV Reader`
2. Drag it onto the canvas
3. Double-click to configure:
   - Click **Browse** → navigate to `data/heart_disease.csv`
   - Click **Autodetect** to detect column types automatically
   - Review the preview table at the bottom
4. Click **OK**
5. Execute: Right-click the node → **Execute** (or press F7)

**What this does**: Loads your CSV data into KNIME as a data table.

**Important**: After configuring a node, you must **execute** it to process the data:
- Right-click → Execute, or
- Select the node and press **F7**, or
- Click the green "play" button in the toolbar

Before execution, you'll see "No Data | Columns: 21" - this means it's configured but hasn't run yet.

**Success indicator**: Green light on the node + "Rows: 10,000 | Columns: 21"

**To view your data**: Right-click → Output Table → View

**Expected output**: 10,000 rows × 21 columns

---

#### Step 3: Statistics Node (Summary Statistics)

1. Search for `Statistics` in the Node Repository
2. Drag it onto the canvas
3. Connect: Drag from CSV Reader's output port (right side) to Statistics input port (left side)
4. Double-click to configure:
   - By default, it calculates stats for all numeric columns
   - No changes needed for basic analysis
5. Click **OK** and execute

**What this does**: Calculates mean, standard deviation, min, max, median, and other statistics for each numeric column.

**To view results**: Right-click → View: Statistics Table

**What to look for**:
- Check min/max values for outliers
- Look at mean vs median (big difference = skewed data)
- Note any columns with unexpected ranges

---

#### Step 4: Missing Value Node (Identify Gaps)

1. Search for `Missing Value` in the Node Repository
2. Drag it onto the canvas
3. Connect it after the CSV Reader (parallel to Statistics is fine)
4. Double-click to configure:
   - For now, go to **Default** tab
   - Set Number (Double) columns to **Remove Row** (or **Mean** to impute)
   - Set String columns to **Remove Row** (or **Most Frequent Value**)
5. Click **OK** and execute

**What this does**: Handles missing values in your dataset. The output table shows how many rows remain after handling.

**What to look for**:
- Compare input rows (10,000) to output rows
- Difference tells you how many rows had missing data
- Check which columns had missing values in the node's "Missing Value Summary" view

---

#### Step 5: Value Counter Node (Class Balance)

1. Search for `Value Counter` in the Node Repository
2. Drag it onto the canvas
3. Connect it after CSV Reader
4. Double-click to configure:
   - In the column selection, move `Heart Disease Status` to the "Include" list
5. Click **OK** and execute

**What this does**: Counts how many patients have "Yes" vs "No" for heart disease.

**Why Heart Disease Status?** This is your **target variable** - what you're trying to predict. Knowing its distribution is critical because:
- **Balanced data (50/50)**: Models train fairly on both outcomes
- **Imbalanced data (e.g., 80/20)**: Models may predict the majority class and look accurate while missing the minority class entirely
- This affects which metrics to trust (accuracy vs precision/recall) and whether you need techniques like oversampling

**To view results**: Right-click → View: Output Table

**What to look for**:
- Is the dataset balanced (roughly 50/50)?
- Or imbalanced (e.g., 90% No, 10% Yes)?
- Imbalanced classes may need special handling during modeling

---

#### Step 6: Linear Correlation Node (Feature Relationships)

1. Search for `Linear Correlation` in the Node Repository
2. Drag it onto the canvas
3. Connect it after CSV Reader (or after Missing Value if you want clean data)
4. Double-click to configure:
   - Select all numeric columns to include
5. Click **OK** and execute

**What this does**: Calculates Pearson correlation between all pairs of numeric variables.

**To view results**: Right-click → View: Correlation Matrix

**What to look for**:
- Values close to 1 or -1 = strong correlation
- Values close to 0 = weak/no correlation
- Look for features strongly correlated with your target variable
- Watch for multicollinearity (features highly correlated with each other)

---

#### Step 7: Histogram Nodes (Feature Distributions)

1. Search for `Histogram` in the Node Repository
2. Drag it onto the canvas
3. Connect it after CSV Reader
4. Double-click to configure:
   - Select a column to visualize (e.g., `Age`, `BMI`, `Cholesterol Level`)
5. Click **OK** and execute

**What this does**: Shows the distribution of values for a single variable.

**Recommended histograms to create:**

| Variable | Type | What to look for |
|----------|------|------------------|
| Age | Demographic | Bell curve? Skewed toward older? |
| BMI | Clinical | Normal distribution, slight right skew typical |
| Blood Pressure | Clinical | Where do most patients fall? |
| Cholesterol Level | Clinical | Distribution spread |
| Triglyceride Level | Biomarker | Usually right-skewed in real data |
| CRP Level | Biomarker | Inflammation marker, typically skewed |

**What to look for**:
- **Normal distribution (bell curve)**: Most values cluster in the middle
- **Skewed right**: Long tail toward high values (common for biomarkers)
- **Skewed left**: Long tail toward low values (less common)
- **Uniform (flat/equal bars)**: Values evenly spread - may indicate synthetic data
- **Outliers**: Bars far from the main distribution

---

#### Your Final EDA Workflow Layout

```
                 ┌─→ [Statistics]
                 │
                 ├─→ [Value Counter: Heart Disease Status]
                 ├─→ [Value Counter: Exercise Habits]
                 ├─→ [Value Counter: Diabetes]
                 ├─→ [Value Counter: Smoking]
                 │
                 ├─→ [Linear Correlation]
                 │
[CSV Reader] ────├─→ [Histogram: Age]
                 ├─→ [Histogram: BMI]
                 ├─→ [Histogram: Blood Pressure]
                 ├─→ [Histogram: Cholesterol Level]
                 ├─→ [Histogram: Triglyceride Level]
                 └─→ [Histogram: CRP Level]
```

**Total nodes: 13** (1 CSV Reader + 1 Statistics + 4 Value Counters + 1 Linear Correlation + 6 Histograms)

This branching structure shows how one data source (CSV Reader) can feed multiple analysis nodes in parallel.

---

#### Step 8: Save Your Workflow

1. **File → Save** (or Ctrl+S)
2. Your workflow is saved as `eda_analysis.knwf` in the workflows folder

---

#### EDA Checkpoint: What You Should Have Learned

After completing the EDA workflow, you should know:

- [ ] How many missing values exist and in which columns
- [ ] Whether classes are balanced (Heart Disease Yes/No)
- [ ] Which numeric features correlate with heart disease
- [ ] The distribution shape of key variables
- [ ] Any outliers or data quality issues

Document your findings before moving to modeling!

---

#### Our EDA Findings (Example Results)

**Finding 1: Data Quality**
- 89 total missing values (9 numeric + 80 categorical encoded as "?")
- All numeric ranges are reasonable (no outliers or data entry errors):
  - Age: 18-80
  - BMI: 18-39
  - Blood Pressure: 120-180
  - Cholesterol: 150-300
  - Sleep Hours: 4-10

**Finding 2: Class Imbalance**
- No (no heart disease): 8,000 (80%)
- Yes (heart disease): 2,000 (20%)
- Dataset is moderately imbalanced - use precision/recall/AUC rather than just accuracy

**Finding 3: Weak Linear Correlations**
- All numeric variable correlations < 0.1
- No multicollinearity issues (good for modeling)
- Suggests relationships may be non-linear or driven by categorical variables

**Note about the Correlation Warning**: KNIME may warn that some columns contain missing values. This is expected - the node automatically excludes those rows when calculating correlations.

**Finding 4: Uniform Distributions (Synthetic Data Indicator)**
- Histograms show roughly equal bar heights across all bins
- Real clinical data typically shows:
  - Age: Often skewed toward older patients in heart disease studies
  - BMI: Bell-curved, slightly right-skewed
  - Triglycerides/CRP: Almost always right-skewed (many low values, few high)
- Uniform distributions suggest this dataset was synthetically generated for educational purposes
- This is fine for learning ML techniques - just note it in your paper's limitations

**Finding 5: Missing Values in Categorical Columns**

Using Value Counter on categorical variables revealed "?" entries (missing data):

| Variable | Missing ("?") | Distribution |
|----------|---------------|--------------|
| Exercise Habits | 25 | High: 3,372 / Medium: 3,332 / Low: 3,271 |
| Diabetes | 30 | No: 5,018 / Yes: 4,952 |
| Smoking | 25 | No: 4,852 / Yes: 5,123 |

- **Total categorical missing: 80**
- Plus 9 numeric missing = **89 total missing values**
- The Statistics node only counts numeric columns - always check categorical variables too!

**Finding 6: Categorical Variables Also Uniformly Distributed**

| Variable | Your Data | Real-world expectation |
|----------|-----------|------------------------|
| Exercise Habits | ~33% / 33% / 33% | Would typically skew toward Low/Medium |
| Diabetes | ~50% / 50% | Real prevalence is ~10-15% |
| Smoking | ~50% / 50% | Real prevalence is ~20-30% |

This further confirms the dataset is synthetic. Real populations don't split this evenly across risk factors.

---

#### What to Include in Your Paper

From EDA, you can write:

> "Exploratory data analysis revealed the dataset contained 10,000 patient records with 21 variables. The target variable (Heart Disease Status) showed moderate class imbalance with 80% negative and 20% positive cases. Linear correlation analysis revealed weak associations (r < 0.1) among all numeric predictors, suggesting relationships may be non-linear or primarily driven by categorical risk factors such as smoking status, diabetes, and family history. Data quality assessment identified 89 missing values (9 in numeric fields, 80 in categorical fields encoded as '?'), representing less than 1% of total data points. No outliers were detected in clinical measurements."

This paragraph demonstrates:
- Dataset description
- Awareness of class imbalance
- Justification for using non-linear models (Random Forest)
- Data quality assessment

**For your Limitations section:**

> "The dataset appears to be synthetically generated, as evidenced by uniform distributions across clinical variables rather than the skewed distributions typical of real patient populations (e.g., right-skewed triglyceride and CRP levels). This does not affect the validity of the machine learning methodology but should be considered when generalizing findings to real-world clinical settings."

This shows:
- Critical thinking about data sources
- Understanding of real vs synthetic data characteristics
- Appropriate caution about generalizability

---

## Phase 2: Data Preprocessing & Workflow Setup

### 2.1 Import Existing Workflows

The project includes two pre-built modeling workflows:
- `workflows/logistic_regression.knwf` - Logistic regression pipeline
- `workflows/random_forest.knwf` - Random forest pipeline

**To import:**
1. File → Import KNIME Workflow
2. Navigate to the `.knwf` file
3. Click Finish

---

### 2.2 Configure CSV Reader

1. Double-click the CSV Reader node
2. Browse to `data/heart_disease.csv`
3. Click **Autodetect** to detect column types
4. Click **OK** and execute (F7)

**Expected result:** 10,000 rows × 21 columns

---

### 2.3 Configure Missing Value Node

The Missing Value node handles incomplete records before modeling.

**Configuration:**
1. Double-click the Missing Value node
2. Go to the **Default** tab
3. For **Number (Double/Float)** → Select **Remove Row**
4. For **String** → Select **Remove Row**
5. Click **OK** and execute

**Why Remove Row?**
- We only have ~500 rows with missing values (5% of data)
- Removing them is simpler than imputation
- We retain 9,500 rows - plenty for training

**Alternative options:**
- **Mean** (for numbers) - Replace missing with column average
- **Most Frequent Value** (for strings) - Replace with mode
- Use these if you can't afford to lose rows

**Result:** 9,500 rows after removing incomplete records

---

### 2.4 Configure Table Partitioner

The Table Partitioner splits your data into training and test sets.

**Configuration:**
1. Double-click the Table Partitioner node
2. Find these settings:

| Setting | Where to Find | Recommended Value |
|---------|---------------|-------------------|
| **Relative (%)** | Top of dialog | 70 or 80 |
| **Sampling Strategy** | Middle of dialog | **Stratified** |
| **Random Seed** | Bottom of dialog | Check "Use random seed" for reproducibility |

**Split Ratio Options:**
- **70/30** - More test data, robust evaluation
- **80/20** - More training data, common default

**Sampling Strategy Options:**
- **Random** - Randomly assigns rows (may not preserve class balance)
- **Stratified** - Preserves class proportions in both splits ✓ **Recommended for imbalanced data**
- **Linear** - Takes first N% (not random, don't use)
- **First Rows** - Same as linear

#### When to Use Each Strategy

| Strategy | Use When | Example |
|----------|----------|---------|
| **Random** | Classes are balanced (50/50) | Spam vs Not Spam with equal samples |
| **Stratified** | Classes are imbalanced | Disease prediction (20% positive, 80% negative) |

**Why does this matter?**

With **Random** sampling on imbalanced data, you might accidentally get:
- Training set: 82% No / 18% Yes
- Test set: 75% No / 25% Yes

This causes two problems:
1. **Training problem**: Model sees fewer positive cases, learns them poorly
2. **Evaluation problem**: Test set has different distribution than real data, metrics are misleading

With **Stratified** sampling:
- Training set: 80% No / 20% Yes ✓
- Test set: 80% No / 20% Yes ✓

Both sets reflect real-world proportions, so your model trains and evaluates fairly.

**Rule of thumb**: If your target variable is imbalanced (less than 40/60 split), use Stratified.

**Note:** When using Stratified, KNIME will ask for a "Class column" - select your target variable (`Heart Disease Status`).

**Random Seed:**
Check "Use random seed" and enter a number (e.g., 42). This makes your results reproducible - same split every time you run the workflow.

---

### 2.5 Add Normalizer Node (Critical!)

**Why normalize?** Numeric features are on different scales:
- Age: 18-80
- Triglycerides: 100-400
- CRP Level: 0.004-15

Without normalization, logistic regression may fail with this error:
> "The algorithm did not reach convergence... The covariance matrix could not be calculated because the observed fisher information matrix was singular. Did you properly normalize the numerical features?"

**Configuration:**
1. Search for **Normalizer** in Node Repository
2. Insert it between **Missing Value** and **Table Partitioner**
3. Double-click to configure:
   - Select **Z-Score Normalization** (standardizes to mean=0, std=1)
   - Include only numeric columns:
     - Age, Blood Pressure, Cholesterol Level, BMI, Sleep Hours
     - Triglyceride Level, Fasting Blood Sugar, CRP Level, Homocysteine Level
   - Exclude categorical columns (KNIME usually auto-detects this)
4. Click **OK** and execute

**Updated workflow:**
```
[CSV Reader] → [Missing Value] → [Normalizer] → [Table Partitioner] → ...
```

**What Z-Score does:**
- Transforms each value: (value - mean) / standard_deviation
- Result: All features have mean=0 and std=1
- This puts features on equal footing for the algorithm

---

### 2.6 Configure Logistic Regression Learner

1. Double-click the Logistic Regression Learner
2. Set **Target column**: `Heart Disease Status`
3. Set **Reference category**: `No` (the negative class)
4. **Feature Selection**: Manual or All (start with all features)
5. Under **Advanced** tab: Set **Maximum epochs** to 500+
6. Click **OK** and execute

**If convergence error persists:**
- Increase epochs (try 500, then 1000)
- Ensure Normalizer is configured correctly
- Reduce number of features

---

### 2.7 Logistic Regression Workflow Structure

```
[CSV Reader] → [Missing Value] → [Normalizer] → [Table Partitioner]
                                                       ↓
                                       ┌───────────────┴───────────────┐
                                       ↓                               ↓
                             Training Data                       Test Data
                                       ↓                               ↓
                          [Logistic Regression Learner] ──────→ [Logistic Regression Predictor]
                                   (trains model)          (applies model)      ↓
                                                                           [Scorer]
```

---

### 2.8 Understanding the Scorer and Confusion Matrix

The **Scorer** compares predictions to actual values.

**Configuration:**
- First Column: `Prediction (Heart Disease Status)` (model's prediction)
- Second Column: `Heart Disease Status` (actual value)

**Confusion Matrix explained:**

|  | Predicted No | Predicted Yes |
|--|--------------|---------------|
| **Actual No** | True Negative (TN) | False Positive (FP) |
| **Actual Yes** | False Negative (FN) | True Positive (TP) |

**Key metrics:**
- **Accuracy** = (TP + TN) / Total — Can be misleading with imbalanced data!
- **Precision** = TP / (TP + FP) — Of predicted Yes, how many were correct?
- **Recall** = TP / (TP + FN) — Of actual Yes, how many did we catch?

---

### 2.9 Interpreting Results: The "All No" Prediction Problem

**What we observed:**
Our logistic regression predicted "No" for every patient:
- Accuracy: 80% (looks good!)
- True Positives: 0 (caught zero heart disease cases!)
- Recall: 0% (useless for detecting disease)

**Why this happened:**
1. **Class imbalance** (80% No / 20% Yes) - Model learns to always predict majority class
2. **Synthetic data** - No real predictive relationships between features and target
3. **Uniform distributions** - Features don't differentiate between classes

**Key lesson:**
> An 80% accuracy on 80/20 imbalanced data is meaningless. A model predicting "No" every time achieves the same accuracy. Always check the confusion matrix and use precision/recall for imbalanced problems.

**For your paper:**
> "The logistic regression model achieved 80% accuracy but demonstrated no predictive capability for the positive class (Heart Disease = Yes), with 0% recall. This result is attributable to class imbalance and the synthetic nature of the dataset, where features were generated without meaningful relationships to the target variable. This finding highlights the importance of examining precision and recall metrics rather than relying solely on accuracy for imbalanced classification problems."

---

```
[CSV Reader] → [Missing Value] → [Table Partitioner]
                                        ↓
                        ┌───────────────┴───────────────┐
                        ↓                               ↓
              Training Data                       Test Data
                        ↓                               ↓
           [Logistic Regression Learner] ──────→ [Logistic Regression Predictor]
                    (trains model)          (applies model)      ↓
                                                            [Scorer]
```

**How it works:**
1. **CSV Reader** - Loads the data
2. **Missing Value** - Removes incomplete rows
3. **Table Partitioner** - Splits data into training (e.g., 80%) and test (20%) sets
4. **Logistic Regression Learner** - Trains model on training data
5. **Logistic Regression Predictor** - Applies trained model to test data
6. **Scorer** - Compares predictions to actual values, calculates accuracy

---

## Phase 3: Model Building

### 3.1 Logistic Regression Workflow

The logistic regression workflow is already configured. Key settings:
- **Missing Value**: Remove Row for both Number and String
- **Normalizer**: Z-Score on numeric columns only
- **Table Partitioner**: 70/30 split, Stratified sampling, seed 42
- **Logistic Regression Learner**: Target = Heart Disease Status, Reference = No, Epochs = 500

**Results:**
- Accuracy: 80% (misleading due to class imbalance)
- Confusion Matrix: Model predicts "No" for all cases
- Recall: 0% for positive class

---

### 3.2 Random Forest Workflow

#### Step 1: Open/Import the Workflow

1. File → Import KNIME Workflow
2. Navigate to `workflows/random_forest.knwf`
3. Click Finish

#### Step 2: What You Should See

The Random Forest workflow contains:
- CSV Reader
- Table Partitioner
- Random Forest Learner
- Random Forest Predictor
- Scorer
- Tree Ensemble Statistics (for feature importance)

**Important Gap**: This workflow is missing the **Missing Value** and **Normalizer** nodes that we added to logistic regression!

#### Step 3: Add Missing Value Node

1. Search for **Missing Value** in Node Repository
2. Drag it between **CSV Reader** and **Table Partitioner**
3. Delete the existing connection (click the line, press Delete)
4. Reconnect: CSV Reader → Missing Value → Table Partitioner
5. Configure (same as logistic regression):
   - Number (Double) → Remove Row
   - String → Remove Row
6. Execute

#### Step 4: Add Normalizer Node (Optional for Random Forest)

**Note**: Random Forest doesn't require normalization like Logistic Regression does. Tree-based algorithms are scale-invariant. However, for consistency with our Logistic Regression workflow:

1. Search for **Normalizer** in Node Repository
2. Insert between Missing Value and Table Partitioner
3. Configure: Z-Score on numeric columns
4. Execute

**Why normalization is optional for Random Forest:**
- Trees split on values, not distances
- Each feature is considered independently
- Scale doesn't affect which split is chosen

You can skip this step for Random Forest without affecting results.

#### Step 5: Configure CSV Reader

1. Double-click CSV Reader
2. Browse to `data/heart_disease.csv`
3. Click **Autodetect**
4. Click **OK** and execute

**Expected result**: 10,000 rows × 21 columns

#### Step 6: Configure Table Partitioner

Same settings as Logistic Regression:
1. **Relative (%)**: 70
2. **Sampling Strategy**: Stratified
3. **Class column**: Heart Disease Status
4. **Use random seed**: Check ✓
5. **Seed**: 42

This ensures both models are evaluated on the exact same test data.

#### Step 7: Configure Random Forest Learner

1. Double-click Random Forest Learner
2. **Target column**: `Heart Disease Status`
3. **Number of models**: 100 (default is fine, can try 200 for more robustness)
4. **Tree options**:
   - Max depth: Leave default or set to 10-15 to prevent overfitting
   - Min node size: 2 or 5

5. Click **OK** and execute

**What Random Forest does:**
- Creates multiple decision trees (a "forest")
- Each tree is trained on a random subset of data and features
- Final prediction is the majority vote across all trees
- Reduces overfitting compared to a single decision tree

#### Step 8: Configure Random Forest Predictor

1. Ensure it's connected to both:
   - Random Forest Learner (model input, blue port)
   - Table Partitioner test output (data input, black port)
2. No configuration needed - it applies the trained model

#### Step 9: Configure Scorer

Same as Logistic Regression:
- First Column: `Prediction (Heart Disease Status)`
- Second Column: `Heart Disease Status`

#### Step 10: Configure Tree Ensemble Statistics

This node extracts feature importance from the Random Forest model.

1. Ensure it's connected to Random Forest Learner output
2. Execute
3. View output: Right-click → View

**What to look for:**
- **Attribute** column lists each feature
- **Split Gain** or **Importance** shows how much each feature contributes to predictions
- Higher values = more important features

#### Final Random Forest Workflow Structure

```
[CSV Reader] → [Missing Value] → [Table Partitioner]
                                        ↓
                        ┌───────────────┴───────────────┐
                        ↓                               ↓
              Training Data                       Test Data
                        ↓                               ↓
           [Random Forest Learner] ───────────→ [Random Forest Predictor]
                    ↓ (model)              (applies model)      ↓
      [Tree Ensemble Statistics]                          [Scorer]
          (feature importance)
```

---

### 3.3 Comparing Models

After running both workflows, compare:

| Metric | Logistic Regression | Random Forest |
|--------|---------------------|---------------|
| Accuracy | 80% | 80% |
| Precision (Yes) | 0% | 0% |
| Recall (Yes) | 0% | 0% |
| True Positives | 0 | 0 |

**Our Results:**
Both models predicted "No" for every patient, achieving 80% accuracy purely by matching the class distribution. Neither model identified any true positive cases.

**Why this happened:**
The synthetic dataset contains no real predictive relationships between features and the target variable. Both linear (Logistic Regression) and non-linear (Random Forest) algorithms failed to find patterns because none exist.

---

### 3.4 Random Forest Feature Importance

Even though predictions were poor, feature importance reveals what the model *tried* to use:

**Top Features by Split Level:**

| Level 0 (Root) | Level 1 | Level 2 |
|----------------|---------|---------|
| Cholesterol Level | BMI | CRP Level |
| BMI | CRP Level | BMI |
| Sleep Hours | Homocysteine Level | Homocysteine Level |
| Fasting Blood Sugar | Triglyceride Level | Sleep Hours |
| CRP Level | Sleep Hours | Cholesterol Level |
| Homocysteine Level | Blood Pressure | Triglyceride Level |

**How to find this in KNIME:**
1. Right-click **Random Forest Learner**
2. Select **View: Attribute Statistics**
3. Look at **# of Splits** column at each level

**To create a Feature Importance Bar Chart in KNIME:**
1. Connect the second output port of **Random Forest Learner** (statistics) to:
2. **RowID** node → Configure: Enable "Create new column with RowID values" (name it "Feature")
3. **Sorter** node → Configure: Sort by "Splits - Level 0" descending
4. **Bar Chart** node → Configure: Category = "Feature", Value = "Splits - Level 0", Aggregation = Sum

**Note on different importance metrics:**
- **Python (Gini Importance)**: Normalized 0-1, measures impurity reduction
- **KNIME (Split Count)**: Raw count of splits across trees (0-100 for 100 trees)
- Rankings should be similar even though scales differ

**Key Observations:**
- Model focused on **numeric biomarkers** (BMI, CRP, Cholesterol, Homocysteine)
- **Categorical variables were largely ignored** (Smoking, Diabetes, Exercise, Family History)
- This is expected: continuous variables offer more potential split points
- Despite using these features, no predictive power was achieved

**For your paper:**

> "Random Forest feature importance analysis revealed the model prioritized numeric biomarkers including BMI, CRP Level, Homocysteine Level, and Cholesterol Level at the root decision levels. However, despite identifying these features for splitting, the model achieved 0% recall for positive cases—identical to Logistic Regression. This indicates the synthetic dataset lacks meaningful predictive relationships between features and the target variable."

---

### 3.5 Sub-Question 1: Lifestyle Factors Analysis

**Research Question:** What are the most influential lifestyle factors contributing to CVD?

**Method:**
1. Duplicate the logistic regression workflow → `logistic_regression_lifestyle`
2. Configure Logistic Regression Learner:
   - Feature Selection: **Manual**
   - Include ONLY: Exercise Habits, Smoking, Alcohol Consumption, Sleep Hours
   - Exclude all clinical/biomarker variables
3. Execute and evaluate

**Results:**

| Metric | All Features | Lifestyle Only |
|--------|--------------|----------------|
| Accuracy | 80% | 80% |
| True Positives | 0 | 0 |
| Recall (Yes) | 0% | 0% |

**Interpretation:**
Lifestyle factors alone provided no predictive improvement over the null model. Both the full-feature and lifestyle-only models predicted "No" for all cases.

**For your paper:**

> "A logistic regression model restricted to lifestyle factors (Exercise Habits, Smoking, Alcohol Consumption, Sleep Hours) achieved 80% accuracy but demonstrated no ability to identify positive CVD cases (0% recall). Performance was identical to the full-feature model, suggesting that in this synthetic dataset, lifestyle variables contain no discriminative signal for cardiovascular disease prediction. In real clinical data, lifestyle factors such as smoking and physical activity are established CVD risk factors and would be expected to show predictive value."

**Note:** Negative results are scientifically valid! Document them properly rather than hiding them.

---

### 3.6 Sub-Question 2: Overall Factors Analysis

**Research Question:** What are the most influential overall factors contributing to CVD?

**Method:** Progressively add features to see if model performance improves.

**Workflows created:**
1. `logistic_regression_baseline` - 3 features
2. `logistic_regression_extended` - 5 features
3. `logistic_regression` (original) - All features
4. `random_forest` - All features (non-linear)

**Results:**

| Model | Features | Accuracy | True Positives | Recall |
|-------|----------|----------|----------------|--------|
| Baseline | Age, BP, Cholesterol | 80% | 0 | 0% |
| Extended | Above + BMI, Smoking | 80% | 0 | 0% |
| Full LR | All 20 features | 80% | 0 | 0% |
| Random Forest | All features | 80% | 0 | 0% |

**Interpretation:**
Adding features provided no improvement. Neither linear (Logistic Regression) nor non-linear (Random Forest) algorithms could identify positive CVD cases regardless of feature set.

**For your paper:**

> "Sub-Question 2 was addressed through progressive model building. A baseline logistic regression using three clinical indicators (Age, Blood Pressure, Cholesterol) achieved 80% accuracy with 0% positive class recall. Extending the model with additional risk factors (BMI, Smoking) produced identical results. A full-feature model and Random Forest classifier also failed to identify any positive cases. The consistency of these null results across model complexity levels confirms the synthetic dataset lacks predictive signal, demonstrating why real clinical data is essential for meaningful CVD risk modeling."

---

### 3.7 What This Means for Real-World Analysis

**With real clinical data, you would expect:**
- Different accuracy between models (Random Forest often outperforms Logistic Regression)
- Non-zero true positive rates
- Meaningful feature importance aligned with medical literature
- Categorical risk factors (Smoking, Diabetes, Family History) appearing in top features

**For real data, Random Forest typically outperforms Logistic Regression when:**
- Relationships are non-linear
- Features interact with each other
- Dataset has many features relative to samples

---

## Phase 4: Model Evaluation

*To be completed*

---

## Troubleshooting

*Common issues and solutions will be added as we encounter them*

---

## Resources

- [KNIME Documentation](https://docs.knime.com/)
- [pandas Documentation](https://pandas.pydata.org/docs/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
