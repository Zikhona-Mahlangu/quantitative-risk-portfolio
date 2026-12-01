# Tyre Treatment Analysis

**Does a one-time spray-on treatment reduce tyre tread wear?**
A statistical analysis in Python using normality testing, a non-parametric hypothesis test, and multiple linear regression.

---

## The question

A "spray-on" tyre treatment is applied once to a tyre. This project investigates to what extent that single application affects tyre durability, specifically tread lifetime.

- **Null hypothesis (H0):** mean tread depth is the same for treated and untreated tyres.
- **Alternative hypothesis (HA):** mean tread depth is *greater* for treated tyres (i.e. they wear less).

## The data

- **30 drivers** (anonymised as ID1 to ID30) were followed for **8 months**.
- **15 drivers had their tyres treated and 15 did not.** Drivers were assigned to the groups **randomly**.
- For each of the four tyres (front-left, front-right, back-left, back-right), the following were recorded **daily**:
  - number of shocks experienced
  - distance travelled (km)
  - tread depth
- Columns in the spreadsheet: `day`, `numshocksFL/FR/BL/BR`, `distances`, `treadmeasureFL/FR/BL/BR`.
- Tread depth values (e.g. 0.00992) appear to be recorded in metres. **[TO CONFIRM: units]**

## Methods

1. **Driving-habit check:** boxplots and summaries to see whether treated and untreated drivers drove under similar conditions and over similar distances.
2. **Normality check:** Q-Q plot, then a Shapiro-Wilk test on the standardised tread measure.
3. **Hypothesis test:** because the data was not normal, a **Wilcoxon rank-sum test** (one-sided, "greater") compared tread depth between the treated and untreated groups.
4. **Regression:** a multiple linear regression of tread wear on distance travelled, number of shocks, and a treatment indicator, to estimate the treatment effect while accounting for the other two factors.
   - How tread wear was calculated: **[TO CONFIRM: e.g. starting depth minus current depth]**

## Results

| Step | Result |
|---|---|
| Driving habits | Drivers drove carefully and under similar conditions; distance travelled was similar between groups |
| Shapiro-Wilk | statistic ≈ 0.925, p ≈ 7.0 × 10⁻⁴⁵, so the data is **not** normally distributed |
| Wilcoxon rank-sum (one-sided) | statistic ≈ 35.8, p ≈ 7.6 × 10⁻²⁸¹; treated tyres had greater tread depth |
| Regression R² | 0.751 |
| Distance coefficient | +9.58 × 10⁻⁸ (p < 0.001): more distance, more wear |
| Shocks coefficient | −2.24 × 10⁻⁶ (p < 0.001): negative, which was unexpected |
| Treatment coefficient | −3.61 × 10⁻⁶ (p < 0.001): treated tyres wear less |

**In plain English:** both methods point the same way. Treated tyres wore less than untreated tyres, and because drivers were randomly assigned and drove similarly, the difference is unlikely to come from driving behaviour.

## Limitations and what I would improve

I want to be upfront about the weaknesses of this analysis:

- **Repeated measurements are treated as independent.** The data holds thousands of daily readings, but only 30 independent drivers. The rank-sum test and regression assume independent observations, so the extremely small p-values (such as 10⁻²⁸¹) overstate the strength of the evidence. A fairer approach is to compute **one wear value per driver** (start depth minus end depth) and compare 15 vs 15 drivers, and to use **cluster-robust standard errors** (clustered by driver) in the regression.
- **Small number of drivers.** 15 per group means real uncertainty remains, even with random assignment.
- **The negative shocks coefficient is unexplained.** One possible reason is that drivers slow down on rough roads, but this was not tested. Shocks and distance may also be correlated, which can distort coefficients.
- **Different measures in different steps.** The rank-sum test uses tread depth; the regression uses tread wear.
- **Coefficients are not directly comparable** across variables because they use different units.

**Planned next steps:** per-driver wear comparison, cluster-robust regression, and a check of the shocks-distance relationship.

## Files

| File | What it is |
|---|---|
| `01_Project_Tyres_D.xlsx.zip` | The (anonymised) dataset |
| `About the Project.pdf` | Slide deck with the full write-up and charts |
| `Code_Python Project.py` | Python code for all analysis steps |

## How to run

1. Unzip `01_Project_Tyres_D.xlsx.zip`.
2. Install the libraries the code imports. **[TO CONFIRM against the imports at the top of the .py file; likely pandas, numpy, scipy, statsmodels, matplotlib]**
3. Run `Code_Python Project.py` and make sure the data file path in the script matches where you saved the spreadsheet.

---

*Part of my [quantitative-risk-portfolio](../README.md) of Quantitative Risk Management, Actuarial and Statistical Analysis projects.*
