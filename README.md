# WHO Data Analysis & Visualization

A comprehensive data science project for analyzing and visualizing global health, demographic, and economic indicators using the World Health Organization (WHO) dataset.

This repository currently contains the data cleaning pipeline, custom bivariate analysis tools, and enhanced diagnostic visualization modules.

---

## 📂 Project Structure

```bash
├── Analysis/
│   ├── __init__.py                # Package imports for easy module reference
│   ├── BivariateAnalysis.py      # Bivariate visualization helpers (numerical vs. categorical, heatmaps, etc.)
│   └── EnhancementAnalysis.py    # Custom styled plots with Motivation-Finding logging
├── Data/
│   └── WHO.csv                    # Raw World Health Organization dataset
├── clean_data/
│   ├── __init__.py                # Package imports for cleaning utilities
│   └── clean_data.py              # Data cleaning and imputation rules
├── who_data.ipynb                 # Interactive Jupyter Notebook for exploratory data analysis (EDA)
└── README.md                      # Project documentation (this file)
```

---

## 🛠️ Modules & Features Done

### 1. Data Cleaning (`clean_data/clean_data.py`)
Prepares the raw `WHO.csv` dataset for exploration and modelling:
* **Missing Value Imputation**: Imputes missing entries using rounded column means for critical fields:
  * `FertilityRate`
  * `CellularSubscribers`
  * `LiteracyRate`
  * `GNI` (Gross National Income)
* **Dimensionality Reduction (Feature Engineering)**: Resolves the high correlation (0.94) between `PrimarySchoolEnrollmentMale` and `PrimarySchoolEnrollmentFemale` by imputing their missing values, averaging them into a single feature (`PrimarySchoolEnrollment`), and dropping the original columns to prevent multicollinearity.
* **Data Formatting**: Rounds numeric demographic features (`Under15`, `Over60`, `ChildMortality`) for clean representation and consistency.

### 2. Custom Bivariate Analysis (`Analysis/BivariateAnalysis.py`)
A collection of helper functions to study relationships between variables:
* `numerical_vs_numerical(...)`: Generates scatter plots or line plots with correlation coefficient calculations.
* `heatmap_correlation(...)`: Plots correlation heatmaps between feature pairs.
* `numerical_vs_categorical(...)`: Draws box plots grouping numerical variables by categorical categories (e.g., Region).
* `categorical_vs_categorical(...)`: Renders stacked bar plots comparing categorical fields.

### 3. Enhanced Visualization (`Analysis/EnhancementAnalysis.py`)
Applies custom aesthetics (sleek dark/light grid theme, muted palettes, clear font hierarchy) and prints stdout narratives explaining the analytical **Motivation** and **Findings** of each plot:
* **Life Expectancy Distribution**: Histograms showing global life expectancy patterns.
* **Literacy Rate vs. Life Expectancy**: Explores how literacy levels correlate with longevity across regions.
* **GNI vs. Life Expectancy**: Visualizes national income against health outcomes.
* **Fertility vs. Child Mortality**: Analyzes regional correlations between higher birth rates and child mortality rates.
* **Technology Penetration vs. Life Expectancy**: Explores mobile phone subscription rates as indicators of infrastructure development.

### 4. Interactive Notebook (`who_data.ipynb`)
Demonstrates the full end-to-end workflow:
* Loading dataset
* Performing initial EDA (shape, summary statistics)
* Executing the data cleaning code
* Utilizing the bivariate and enhancement analysis visualization modules

---

## 🚀 Getting Started

### Prerequisites
Make sure you have the following Python libraries installed:
```bash
pip install pandas numpy seaborn matplotlib jupyter
```

### Running the Analysis
1. **Interactive Notebook**:
   Open and run `who_data.ipynb` to step through the data cleaning and visualize the findings:
   ```bash
   jupyter notebook who_data.ipynb
   ```

2. **Programmatic Usage**:
   You can easily import the modules in your own Python scripts:
   ```python
   import pandas as pd
   from clean_data.clean_data import cleaning_the_data
   from Analysis.EnhancementAnalysis import plot_life_expectancy_distribution

   # Load raw data
   data = pd.read_csv('Data/WHO.csv')

   # Clean data
   cleaning_the_data(data)

   # Run visualization
   plot_life_expectancy_distribution(data)
   ```

---

## 🔮 Future Roadmap

- [ ] **Machine Learning Model**: Train predictive models (e.g., Regression to predict `LifeExpectancy` or classification models for developmental levels).
- [ ] **API Implementation**: Expose the model predictions and cleaned statistics via a RESTful API (e.g., FastAPI or Flask).
- [ ] **Interactive Dashboard**: Build a Streamlit or Dash interface to let users dynamically filter and explore indicators.
