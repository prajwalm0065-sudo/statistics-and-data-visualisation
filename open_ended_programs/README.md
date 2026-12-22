# Open-Ended Programs: Outputs and Observations

Run with `python solutions.py <data_folder>` (run from the folder that contains `images/`).

| File in data folder | Used in | Source (GitHub mirror) |
|---|---|---|
| sms.tsv | OE1 | justmarkham/pycon-2016-tutorial |
| secom.data, secom_labels.data | OE2 | LakshmiNakshatra SECOM repository |
| ames.txt | OE3 | wblakecannon/ames (full 2,930 rows) |
| student-mat.csv | OE4 | arunk13/MSDA-Assignments |
| INFY.csv | OE5 | purnakam/INFY.NS-analysis |
| covid.csv (owid-covid-data.csv) | OE6 | owid/covid-19-data |

## OE1: Spam Detection (Naive Bayes)

**Output**
```
Messages: 5574 | Missing: 0 | Ham: 4827 (86.6%) | Spam: 747 (13.4%)
Top spam words: free 224, txt 163, ur 144, mobile 127, text 125, stop 123, claim 113, reply 104, www 98, prize 93
Top ham words : gt 318, lt 316, just 297, ok 288, ll 266, ur 247, know 237, good 235, like 234, got 233
Priors: P(ham)=0.8659, P(spam)=0.1341
Accuracy 0.9848 | Precision 0.9783 | Recall 0.9060 | F1 0.9408
Confusion matrix: TN=963 FP=3 FN=14 TP=135

Threshold  TN  FP  FN  TP
0.1       950  16  11 138
0.3       961   5  13 136
0.5       963   3  14 135
0.7       964   2  15 134
0.9       965   1  18 131

P(word|ham), P(word|spam):  free 0.00085, 0.00846 | love 0.00297, 0.00046 | ur 0.00312, 0.00536
```
![](images/oe1_classes.png)
![](images/oe1_topwords.png)
![](images/oe1_wordclouds.png)
![](images/oe1_confusion.png)
![](images/oe1_prior.png)

**Observations**
- The data is imbalanced. Predicting every message as ham would already give about 86.6% accuracy, so precision and recall are needed.
- The model is very precise (3 false alarms) but misses 14 of 149 spam messages.
- Raising the threshold reduces false positives and increases missed spam.
- "free" is about 10 times as likely in spam as in ham; "love" is mainly a ham word.
- "gt" and "lt" are leftovers of HTML codes in the text, not real words.
- A higher prior P(spam) raises the posterior. For the example word, a prior of 0.2 gives a posterior of 0.667.
- Limitations: Bag of Words ignores word order, and Naive Bayes assumes words are independent within a class.

## OE2: Manufacturing Quality Control

**Output**
```
Poisson (365 days): mean 3.033, variance 2.658
Observed (0,1,2,3,4,5+): 14 50 91 71 68 71
Expected               : 18.2 54.5 81.8 81.8 61.3 67.4
Chi-square 4.707, p = 0.453

Normal (n=1000): mean 49.836, SD 2.045
Within 1/2/3 SD: 67.3% / 94.3% / 99.8%
Chi-square (fitted, 10 bins) 5.40, df 7, p = 0.611

SECOM: 1567 rows, 590 sensors | Pass 1463 (93.4%), Fail 104 (6.6%)
Missing values: 41951 (4.54%) | Sensors over 80% missing: 8 | Retained: 582
Top |Cohen's d|: Sensor_060 0.634, Sensor_104 0.614, Sensor_511 0.533, Sensor_349 0.530, Sensor_432 0.485
Sensor_060 mean: Pass 2.556, Fail 8.515 | t = -6.248, p = 5.3e-10
```
![](images/oe2_poisson.png)
![](images/oe2_normal.png)
![](images/oe2_boxplots.png)

**Observations**
- Synthetic defect counts: p > 0.05, so there is no evidence against Poisson(3).
- Synthetic dimensions follow the 68-95-99.7 rule closely, and normality is not rejected.
- SECOM is highly imbalanced, so accuracy alone would mislead.
- Sensor_060 differs significantly between Pass and Fail (medium effect). This does not show that it causes failure.
- The sensor was chosen after screening 582 of them, so its p-value is optimistic. The boxplots also show many outliers.

## OE3: House Price Regression

*Uses the full Ames data (2,930 rows), not the 2,051-row `train.csv` named in the notebook, so values will differ with that file.*

**Output**
```
Rows: 2930 | Missing in selected columns: Garage Area 1
SalePrice: mean 180796, median 160000, min 12789, max 755000
Gr Liv Area: mean 1499.7, median 1442

Correlation with SalePrice   Pearson  Spearman
Overall Qual                 0.799    0.809
Gr Liv Area                  0.707    0.723
Garage Area                  0.640    0.661
Year Built                   0.558    0.681
TotRms AbvGrd                0.495    0.499
Lot Area                     0.267    0.429

SalePrice = 13289.63 + 111.69 * Gr Liv Area
SSE 9.355e12 | SST 1.869e13 | R² 0.4995 | MSE 3.193e9 | RMSE 56504.88
```
![](images/oe3_heatmap.png)
![](images/oe3_regression.png)
![](images/oe3_residuals.png)

**Observations**
- Living area has a strong positive relationship with price. Each extra square foot goes with about $111.69 more.
- Living area explains about 50% of the variation in price.
- The typical size of the prediction error (RMSE) is about $56,500.
- Residuals spread out as predicted price rises (heteroscedasticity).
- A few very large houses sold cheaply and are clear outliers.

## OE4: Student Performance

**Output**
```
395 rows, 33 columns, no missing values or duplicates
G3: mean 10.42, SD 4.58, median 11, range 0-20
Female: n=208, mean 9.97 | Male: n=187, mean 10.91
Welch t = -2.065, p = 0.0396, difference -0.95, 95% CI (-1.85, -0.05), d = -0.21
Paired G3 - G1: mean -0.49, t = -3.552, p = 0.00043, 95% CI (-0.77, -0.22)
One-sample vs 12: t = -6.875, p = 2.4e-11
Chi-square (Medu vs result): 6.39, df 4, p = 0.172
Chi-square (grouped):        6.28, df 3, p = 0.099
Absences vs G3:  Pearson 0.034 (p=0.497), Spearman 0.018 (p=0.725)
Study time vs G3: Pearson 0.098 (p=0.052), Spearman 0.105 (p=0.037)
Simple regression: G3 = 9.33 + 0.53*studytime | R² 0.0096, MSE 20.74, RMSE 4.55
Multiple regression: intercept 8.62; studytime 0.477, absences 0.033, failures -2.115, Medu 0.631, Fedu -0.189
Train: R² 0.169, MSE 17.46, RMSE 4.18 | Test: R² 0.053, MSE 19.41, RMSE 4.41
OLS: F = 12.58, p = 3.9e-11 (significant: failures, Medu)
```
![](images/oe4_hist.png)
![](images/oe4_gender.png)
![](images/oe4_paired.png)
![](images/oe4_absences.png)
![](images/oe4_studytime.png)
![](images/oe4_simplereg.png)
![](images/oe4_diagnostics.png)

**Observations**
- Many students scored 0, which makes the grade distribution non-normal.
- Males scored slightly higher. The difference is significant but small.
- Final grades are significantly lower than first-period grades, and the mean is below the benchmark of 12.
- Mother's education and pass/fail show no significant association at 5%.
- Absences and study time have very weak relationships with the final grade.
- Past failures is the strongest predictor. The model explains little, especially on test data.
- Residuals are skewed, with departures from normality in the tails.

## OE5: Stock Market Analysis (INFY.NS)

*Uses a saved copy covering 29 Mar 2022 to 28 Mar 2025. A fresh Yahoo Finance download would give a later period and different values.*

**Output**
```
743 trading days, no missing values or duplicate dates
Log return: mean -0.00015, SD 0.01565, min -0.0990, max 0.0763, skew -0.613, excess kurtosis 4.90
Shapiro-Wilk W = 0.9495, p = 3.1e-15 | D'Agostino K² = 127.75, p = 1.8e-28
Seasonal range: additive -14.38 to 11.67 | multiplicative 0.990 to 1.009
Train 594, test 149 (from 27 Aug 2024)
ADF prices: -1.80, p = 0.379 | ADF first difference: -22.35, p < 0.001
ARIMA(0,1,0): AIC 5380.97, BIC 5385.35 | ARIMA(1,1,1): AIC 5379.84, BIC 5393.00
Ljung-Box p: lag 10 = 0.405, lag 20 = 0.350

Model          MAE     RMSE    MAPE
ARIMA(0,1,0)   72.02   99.63   4.06%
SMA-30        100.44  113.26   5.47%
Holt          162.38  224.12   9.26%

30-day forecast: 1570.65 (95% CI: day 1 1523.85-1617.45; day 30 1314.31-1826.99)
```
![](images/oe5_close.png)
![](images/oe5_returns.png)
![](images/oe5_additive.png)
![](images/oe5_multiplicative.png)
![](images/oe5_ma.png)
![](images/oe5_acf.png)
![](images/oe5_resid.png)
![](images/oe5_forecasts.png)
![](images/oe5_30day.png)

**Observations**
- Returns are not normal: they have fat tails and negative skew.
- Prices are non-stationary; one difference makes them stationary.
- The seasonal effect is very small (about ±1%). Decomposition alone does not prove seasonality.
- AIC slightly favours ARIMA(1,1,1); BIC favours the simpler ARIMA(0,1,0).
- No significant residual autocorrelation remains in ARIMA(0,1,0).
- ARIMA performs best on this test period. Holt extends the upward trend while the price later fell.
- The forecast interval widens as the horizon grows.

## OE6: COVID-19 (India)

**Output**
```
India: 1682 rows, 5 Jan 2020 to 12 Aug 2024 | 8 missing per numeric column | 0 duplicate dates
                new_cases   new_deaths
mean              26906.7        318.8
median                  0            0
std              175265.0       1958.4
max             2738957        28982
Days with zero new cases: 85.7%
Total cases 45,041,748 | Total deaths 533,623
Peak 7-day average: 391,280 cases per day (9 May 2021)
Correlation (cases, deaths): 0.835
Regression: deaths = 67.63 + 0.00933 * cases | R² 0.698, RMSE 1076.38
Non-zero reports only: 232 rows, correlation 0.805
```
![](images/oe6_total.png)
![](images/oe6_daily.png)
![](images/oe6_ma.png)
![](images/oe6_regression.png)

**Observations**
- This version of the data records mostly weekly totals, with zeros on other days. So the "daily" maximum is really a weekly total, and the median is 0.
- The 7-day average recovers the daily level and shows the largest wave in April-May 2021.
- Cases and deaths are strongly positively associated, but deaths lag cases and reporting affects both, so this is not a causal estimate.
- Missing values were dropped pairwise for correlation and regression.
