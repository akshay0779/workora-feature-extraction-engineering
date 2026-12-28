# [Day 3] Feature Extraction Engineering — Workora Data Science (Task 2)

This repository completes **Day 3 · Task 2: Feature Extraction Engineering** for the Data Science track. It engineers synthetic helper variables — **ratios** (`ctr`, `cpc`, `price_to_region`), **calendar/cyclical date features** (`day_of_week`, `is_weekend`, `month`, `sin_doy`, `cos_doy`), and **latent components** (train-fitted `PCA` components + interaction `engagement_price_component`) — and measures the test $R^2$ lift against a raw-feature baseline, with strict input validation and automated unit tests.

## Project Structure
- `src/feature_engineering.py` — Input validation (`InputValidationError`), synthetic campaign data generator, ratio/date/component transformers, and baseline vs. engineered evaluation (`evaluate_feature_engineering`).
- `scripts/run_feature_engineering.py` — CLI entry point reporting engineered features, baseline vs. engineered $R^2$ / RMSE lift, optional CSV export, and `[INPUT ERROR]` messages on invalid parameters.
- `tests/test_feature_engineering.py` — Automated `unittest` suite covering ratio/date accuracy, leak-free PCA transforms, $R^2$ lift, invalid input handling, and CLI exit codes.
- `requirements.txt` & `environment.yml` — Dependencies (`pandas`, `numpy`, `scikit-learn`).

---

## How to Run It

### 1. Clone the Repository
```bash
git clone https://github.com/akshay0779/workora-feature-extraction-engineering.git
cd workora-feature-extraction-engineering
```

### 2. Set Up the Environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Feature Extraction & Measure $R^2$ Lift
- **Run with default 500-row dataset and 2 PCA components:**
  ```bash
  python scripts/run_feature_engineering.py
  ```

- **Customize PCA components, model, and export engineered CSV:**
  ```bash
  python scripts/run_feature_engineering.py --rows 600 --n-components 3 --model ridge --out output/engineered.csv
  ```

- **Example of clear input validation error handling:**
  ```bash
  python scripts/run_feature_engineering.py --n-components 99
  # [INPUT ERROR] Invalid n_components '99'. '--n-components' must be an integer between 1 and 5.
  ```

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```
