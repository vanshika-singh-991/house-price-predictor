# Day 02 — House Price Predictor 🏠

Pandas aur Scikit-learn se house price prediction — Linear Regression model.

## Kya karta hai
- 120 houses ka data load karta hai (area, bedrooms, age, distance, price)
- Data ko 80% train / 20% test mein split karta hai
- Linear Regression model train karta hai aur test data par check karta hai
- Har feature ka price par asar batata hai (coefficients)
- Ek naye ghar ka price predict karta hai
- 2 charts banata hai: Actual vs Predicted aur Price vs Area

## Results (tested)
- **R² score: 0.908** — model price ka 91% variation samajhta hai
- **MAE: ₹3.21 lakh** — average galti sirf ₹3.21 lakh
- **Example:** 1800 sqft, 3 BHK, 5 saal purana, 4 km door ghar → **₹42.48 lakh**

## Run karo
```bash
pip install -r requirements.txt
python house_price_predictor.py
```

## Output
- `actual_vs_predicted.png` — actual vs predicted price, perfect-prediction line ke saath
- `price_vs_area.png` — area ke hisaab se price, bedrooms ke colour mein
- `predictions.csv` — test houses ki actual aur predicted price

## Seekha kya
- `train_test_split` se model ko unseen data par test karna
- `LinearRegression`, `r2_score`, `mean_absolute_error`
- Coefficients se samajhna: har extra sqft ~₹0.011 lakh, har extra bedroom ~₹5.92 lakh
- Prediction ko chart se present karna

Day 2 of my daily Python / Data Science projects 🚀
