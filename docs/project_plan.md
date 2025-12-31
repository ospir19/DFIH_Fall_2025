# CVD Analysis Project Plan

## Current Assets
- `workflows/logistic_regression.knwf` - Base logistic regression pipeline
- `workflows/random_forest.knwf` - Random forest pipeline with feature importance
- `data/heart_disease.csv` - Heart disease dataset (10,000 patients, 21 variables)
- `docs/step_by_step_guide.md` - Reproducibility guide (updated as we work)
- Paper draft (Introduction, Literature Review, Conceptual Framework, Methodology)

---

## Phase 1: Exploratory Data Analysis (EDA)

### 1.1 Python EDA (Learn pandas/matplotlib)
- [ ] Load data with pandas
- [ ] Summary statistics (describe())
- [ ] Check missing values
- [ ] Class balance (value_counts on target)
- [ ] Correlation matrix with heatmap
- [ ] Feature distributions (histograms)

### 1.2 KNIME EDA (Learn KNIME data exploration)
- [ ] Add Statistics node for summary statistics
- [ ] Add Missing Value node to identify gaps
- [ ] Add Value Counter node for class balance check
- [ ] Add Linear Correlation node for correlation matrix
- [ ] Add histogram/bar chart nodes for feature distributions

### 1.3 Document EDA Findings
- [ ] Identify top correlated features with CVD outcome
- [ ] Note any data quality issues
- [ ] Select candidate features for modeling (inform 3-feature and 5-feature choices)

---

## Phase 2: Workflow Improvements

### 2.1 Logistic Regression Workflow
- [ ] Verify Missing Value node configuration
- [ ] Add ROC Curve node for AUC evaluation
- [ ] Configure for 3-feature baseline run
- [ ] Configure for 5-feature extended run

### 2.2 Random Forest Workflow
- [ ] Add Missing Value node (currently missing)
- [ ] Add ROC Curve node for AUC evaluation
- [ ] Verify Tree Ensemble Statistics outputs feature importance

---

## Phase 3: Run Analysis

### 3.1 Sub-Question 1: Lifestyle Factors
- [ ] Isolate lifestyle variables in dataset
- [ ] Run logistic regression on lifestyle factors only
- [ ] Document negative results with proper interpretation

### 3.2 Sub-Question 2: Overall Factors
- [ ] Run Baseline Model (3 features) - Logistic Regression
- [ ] Run Extended Model (5 features) - Logistic Regression
- [ ] Run Advanced Model - Random Forest with best features
- [ ] Compare model performance metrics
- [ ] Extract feature importance rankings

---

## Phase 4: Deliverables

### 4.1 Visualizations for Paper
- [ ] Correlation heatmap
- [ ] Feature importance bar chart
- [ ] ROC curves comparison
- [ ] Model performance comparison table

### 4.2 Paper Sections
- [ ] Complete Results section with analysis outputs
- [ ] Complete Discussion section with interpretation
- [ ] Add figures and tables

---

## Execution Order
1. EDA first (informs feature selection)
2. Fix workflow gaps
3. Run Sub-Question 1 analysis
4. Run Sub-Question 2 analysis (baseline → extended → advanced)
5. Generate visualizations
6. Write up results

---

## Notes
- Negative results from lifestyle factors analysis are scientifically valid - document properly
- Keep all workflows reproducible
- Export key outputs for paper figures
