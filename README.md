# Day 02 — House Price Predictor (C++ Rewrite)

House price prediction using multiple linear regression, written from scratch in C++17 — no external libraries, no Python.

This is a rewrite of my Day 02 daily project, which was originally built in Python with Pandas and scikit-learn. Same data, same model, same results — a new stack.

## What it does

- Loads data for 120 houses (area, bedrooms, age, distance from the city centre, price)
- Splits the data into 80% training (96 houses) and 20% test (24 houses), using the exact same split as the original project (random_state 42)
- Fits an ordinary least squares multiple linear regression model, implemented from scratch: normal equations solved with Gaussian elimination and partial pivoting
- Evaluates the model on the test houses and prints R², MAE and RMSE
- Shows the effect of each feature on price (regression coefficients)
- Predicts the price of a new house
- Generates an HTML report with two SVG scatter charts: Actual vs Predicted and Price vs Area

## Results (tested)

- **R² score: 0.908** — the model explains 90.8% of the variation in price
- **MAE: ₹3.21 lakh** — average error of only ₹3.21 lakh
- **RMSE: ₹4.00 lakh**
- **Example:** an 1800 sqft, 3 BHK, 5-year-old house, 4 km away → **₹42.48 lakh**

Feature coefficients (₹ lakh per unit):

| Feature | Coefficient |
| --- | --- |
| Area (sqft) | 0.011 |
| Bedrooms | 5.923 |
| Age (years) | -0.323 |
| Distance (km) | -1.329 |
| Intercept | 11.24 |

These results are identical to the original Python version: same R² (0.908), same MAE (₹3.21 lakh), same example prediction (₹42.48 lakh), and every one of the 24 test predictions matches the original to two decimal places. That is expected — the C++ program reproduces the original train/test split exactly (see "How the split was reproduced" below) and solves the same least-squares problem.

## How to run

```bash
g++ -O2 -o predictor main.cpp
./predictor
```

Run it from this folder so the program finds `data/houses.csv`.

## Output

- `predictions.csv` — actual and predicted prices for the 24 test houses
- `results.txt` — R², MAE, RMSE, coefficients and the example prediction
- `report.html` — the results with two inline SVG charts (Actual vs Predicted, and Price vs Area coloured by bedrooms)

## How the split was reproduced

The original project used scikit-learn's `train_test_split` with `test_size=0.2` and `random_state=42`. scikit-learn shuffles the row order with NumPy's legacy `RandomState`, which is the MT19937 generator seeded with 42. This program implements that same generator and shuffle from scratch (in `main.cpp`), so the 24 test houses are the same ones, in the same order, as in the original project. The regression itself is then solved with the normal equations instead of scikit-learn's solver, and the two agree to the precision shown above.

## What I learned

- Implementing ordinary least squares from scratch: the normal equations and Gaussian elimination
- How a fixed random seed makes a train/test split reproducible — and how to reproduce another library's shuffle exactly
- Reading coefficients: each extra sqft adds ~₹0.011 lakh, each extra bedroom adds ~₹5.92 lakh, each extra year of age lowers the price by ~₹0.32 lakh, and each extra kilometre from the city centre lowers it by ~₹1.33 lakh
- Building charts as inline SVG in an HTML report instead of image files

Day 2 of my daily projects — rewritten in C++.
