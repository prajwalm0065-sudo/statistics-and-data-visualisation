
# Statistics and Data Visualisation

Outputs and observations for the programs in this repository.

## Contents

1. [Data Visualisation](#1-data-visualisation)
2. [Conditional Probability](#2-conditional-probability)
3. [Rolling a Die](#3-rolling-a-die)
4. [Discrete Distributions](#4-discrete-distributions)
5. [Continuous Distributions and CLT](#5-continuous-distributions-and-clt)
6. [Correlation and Regression](#6-correlation-and-regression)
7. [Curve Fitting](#7-curve-fitting)
8. [Web Applications](#8-web-applications)

## 1. Data Visualisation

File: `datavisualization.py`

```text
  Name  Marks
0    A     65
1    B     72
2    C     81
3    D     55
4    E     90
72.6
10 0.6
100 0.52
1000 0.519
10000 0.4941
```

![Student marks bar chart](outputs/student_marks.png)

![Histogram of marks](outputs/marks_distribution.png)

![Coin toss with 10000 tosses](outputs/coin_toss_simulation.png)

**Observations**

- The average mark is 72.6. E scored the highest (90) and D the lowest (55).
- Each histogram bar has a frequency of 1, so five values are too few to show the shape of a distribution.
- The proportion of heads was 0.6, 0.52, 0.519 and 0.4941 for 10, 100, 1000 and 10000 tosses, moving towards 0.5 (Law of Large Numbers).
- The coin toss chart shows the last run (10000 tosses). The results are random and change on every run.

## 2. Conditional Probability

File: `probability.py`

```text
0.5
0.6666666666666667
41.67%,62.5%
```

**Observations**

- P(ML | Python) = 30/60 = 0.5: half of the Python students also know ML.
- P(fails subject 1 | fails subject 2) = 0.10/0.15 = 0.667.
- P(football | cricket) = 41.67% but P(cricket | football) = 62.5%, so P(A|B) and P(B|A) are generally not equal.

## 3. Rolling a Die

File: `rolling_a_die.py` (100000 rolls)

| Face | Count | Probability |
|---|---|---|
| 1 | 16661 | 0.16661 |
| 2 | 16651 | 0.16651 |
| 3 | 16492 | 0.16492 |
| 4 | 16735 | 0.16735 |
| 5 | 16850 | 0.16850 |
| 6 | 16611 | 0.16611 |

![Die roll counts](outputs/rolling_dice_simulation.png)

**Observations**

- Every face has a probability close to the theoretical 1/6 = 0.1667.
- The bars are nearly equal, which shows a uniform distribution.

## 4. Discrete Distributions

File: `Distributions.ipynb`

### Binomial (n = 20, p = 0.35)

Mean and variance:

```text
 Mean = 7.0000 (Theory: np=7.0)
4.550000000000001
```

Second moment, skewness, P(X ≤ 10) and P(X = 7):

```text
np.float64(53.55)
```

```text
0.14064216928154866
```

```text
0.9468333856370539
```

```text
0.18440118638393135
```

![Binomial PMF](outputs/Distributions_12_0.png)

**Observations**

- The mean is 7 (= np) and the variance is 4.55 (= np(1 − p)).
- The small positive skewness (0.14) means a slightly longer right tail.
- About 94.7% of the time there are 10 or fewer successes.

### Poisson

Simulation for λ = 10: theoretical mean, then simulated mean.

```text
10.0
10.0718
```

![Poisson PMF for different lambda](outputs/Distributions_13_0.png)

**Observations**

- The simulated mean (10.07) is very close to the theoretical mean (10).
- As λ increases the curve shifts right, spreads out and looks more symmetric.

### Geometric (p = 0.3)

P(X = 1) and P(X ≤ 5):

```text
0.3
```

```text
0.83193
```

![Geometric PMF](outputs/Distributions_14_0.png)

**Observations**

- The first trial is the most likely to give the first success, and the probability falls with each trial.
- P(X ≤ 5) = 0.832, so there is about an 83% chance of a success within 5 trials.

## 5. Continuous Distributions and CLT

File: `Dist_pythonlab.ipynb`

### Normal distribution

```text
68-95-99.7:
P(-1<Z<1) = 0.682689)
P(-2<Z<2) = 0.954500)
P(-3<Z<3) = 0.997300)
```

```text
Score = 60: Z = -1.00, Percentile = 15.9%
Score = 70: Z = 0.00, Percentile = 50.0%
Score = 80: Z = 1.00, Percentile = 84.1%
Score = 90: Z = 2.00, Percentile = 97.7%
```

**Observations**

- The results verify the 68-95-99.7 rule.
- A Z-score gives the number of standard deviations from the mean. A score of 90 (Z = 2) is at the 97.7th percentile.

### Exponential distribution (λ = 1)

```text
Exp(lam = 1): Mean = 1.0, Var = 1.0
P(x>2) = 0.135335
P(x>3|x>1) = 0.135335
```

**Observations**

- P(X > 3 | X > 1) equals P(X > 2) = 0.135335, which verifies the memoryless property.

### Central Limit Theorem

![Sample means of Exp(1)](outputs/Dist_pythonlab_8_0.png)

**Observations**

- The population is skewed, but the sample means become more bell-shaped as n grows from 5 to 200.
- The average of the sample means stays close to 1 and their spread becomes narrower.

## 6. Correlation and Regression

File: `Correlation_analysis.ipynb` (study hours vs exam marks)

### Pearson correlation

```text
Pearson r (manual) = 0.456497
Pearson r (scipy)  = 0.456497, p=0.184780
```

### Regression

```text
byx = 2.2288  (Y on X slope)
bxy = 0.0935  (X on Y slope)
r²  = byx × bxy = 0.2084  (should = 0.2084)
```

```text
Line Y on X: y = 2.2288x + 49.0300
Line X on Y: x = 0.0935y + 1.1945
```

```text
Predicted marks for 15 hours = 82.46
```

### Spearman rank correlation

```text
Spearman ρ (manual) = -0.842424
Spearman ρ (scipy)  = -0.842424
```

### OLS model, confidence intervals and predictions

```text
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                      y   R-squared:                       0.208
Model:                            OLS   Adj. R-squared:                  0.109
Method:                 Least Squares   F-statistic:                     2.106
Date:                Wed, 02 Dec 2026   Prob (F-statistic):              0.185
Time:                        14:41:59   Log-Likelihood:                -40.395
No. Observations:                  10   AIC:                             84.79
Df Residuals:                       8   BIC:                             85.40
Df Model:                           1                                         
Covariance Type:            nonrobust                                         
==============================================================================
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
const         49.0300     12.219      4.013      0.004      20.853      77.207
x1             2.2288      1.536      1.451      0.185      -1.313       5.770
==============================================================================
Omnibus:                       11.904   Durbin-Watson:                   1.378
Prob(Omnibus):                  0.003   Jarque-Bera (JB):                5.493
Skew:                          -1.577   Prob(JB):                       0.0642
Kurtosis:                       4.800   Cond. No.                         20.3
==============================================================================

Notes:
[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
[[20.85263471 77.20730535]
 [-1.312817    5.77035946]]
        mean    mean_se  mean_ci_lower  mean_ci_upper  obs_ci_lower  \
0  57.945055   7.021196      41.754147      74.135963     18.987584   
1  82.461538  12.785114      52.979013     111.944064     36.366438   

   obs_ci_upper  
0     96.902525  
1    128.556639
```

![Regression, residual and rank plots](outputs/Correlation_analysis_14_0.png)

**Observations**

- r = 0.456 is a weak to moderate positive correlation. With p = 0.185 it is not significant at the 5% level.
- The outlier (12 hours, 40 marks) weakens the relationship.
- R² = 0.208, so study hours explain only about 21% of the variation in marks.
- Estimated marks increase by about 2.23 per study hour.
- The prediction at 4 hours (57.95) is interpolation. The prediction at 15 hours (82.46) is extrapolation and less reliable.
- Spearman ρ = −0.842 shows the two judges rank in nearly opposite order. Reversing one judge's ranks keeps the magnitude and changes the sign.
- The residual plot shows a pattern and one large outlier, not a random scatter.

## 7. Curve Fitting

File: `CurveFitting.ipynb`

### Linear

```text
Linear: y = 2.5000x + 1.8000
R² = 1.0000
```

### Polynomial (degree 15)

```text
Quadratic: y = 0.0004x² + 0.0006x 
R² = 0.9890
```

### Exponential

```text
Exponential: y = 2.0253•e^(-0.8187x)
R² = 0.9994
```

### Power

```text
Power: y = 28.4997•x^17.3535
R² = 0.4100
```

![Four curve fits](outputs/CurveFitting_10_0.png)

**Observations**

- The linear fit is perfect (R² = 1) because the noise is set to 0. More noise scatters the data and weakens the fit.
- The data for the second fit is quadratic, but degree 15 is used, so the curve follows the noise (overfitting) despite R² = 0.989. The two printed values are the first two coefficients of the degree-15 polynomial, not x² and x terms. Degree 1 underfits.
- The exponential fit is very good and the negative exponent shows exponential decay.
- The power fit is poor (R² = 0.41) with the data generated using x^20.
- Note: the power output above is the saved notebook output. Running the current code again gives `nan`, because the noise makes some y values negative and their logarithm is undefined.

## 8. Web Applications

### Discrete Probability Distributions

File: `Discrete Probability Distributions (2).html`

![Binomial module](outputs/app_binom.png)

**Observations**

- For Bin(20, 0.35) the app gives the same mean, variance, skewness and P(X = 7) as the notebook.
- The Binomial module works. Poisson and Geometric are marked as coming soon.

### Continuous Probability Distributions: Industry Applications

Files: `vibecodig_web_app/`

#### Normal: manufacturing quality control

![Normal module](outputs/app_normal.png)

**Observations**

- With μ = 10 mm, σ = 0.05 mm and limits 9.90 to 10.10 mm, 95.45% of shafts meet the specification and 4.55% are defective.

#### Exponential: cloud request inter-arrival time

![Exponential module](outputs/app_exponential.png)

**Observations**

- With λ = 12 requests per minute the mean gap is 5 s and P(T ≤ 5 s) = 63.21%.

#### Central Limit Theorem: warehouse processing time

![CLT module](outputs/app_central.png)

**Observations**

- This page has the layout and explanation only. The calculations are not implemented yet.
