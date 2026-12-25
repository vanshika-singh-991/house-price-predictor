"""
Day 02 — House Price Predictor
Pandas + Scikit-learn + Matplotlib se house price prediction.
Run:  python house_price_predictor.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

sns.set_style("whitegrid")

# 1. Data load karo
df = pd.read_csv("data/houses.csv")
print("Total houses:", len(df))
print(df.head(), "\n")
print(df.describe().round(2), "\n")

# 2. Features aur target
features = ["Area_sqft", "Bedrooms", "Age_years", "Distance_km"]
X = df[features]
y = df["Price_lakhs"]

# 3. Train / test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {len(X_train)} houses, Test: {len(X_test)} houses\n")

# 4. Linear Regression model train karo
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Test data par predict karo aur score nikalo
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
print(f"R² score: {r2:.3f}")
print(f"MAE: ₹{mae:.2f} lakh  (average galti)")
print(f"RMSE: ₹{rmse:.2f} lakh\n")

# 6. Har feature ka asar (coefficients)
coef = pd.Series(model.coef_, index=features).round(3)
print("Feature coefficients (₹ lakh per unit):")
print(coef.to_string(), "\n")
print(f"Intercept: ₹{model.intercept_:.2f} lakh")

# 7. Example: ek naya ghar predict karo
new_house = pd.DataFrame([{
    "Area_sqft": 1800, "Bedrooms": 3, "Age_years": 5, "Distance_km": 4
}])
print("\nExample house (1800 sqft, 3 BHK, 5 yrs old, 4 km):",
      f"₹{model.predict(new_house)[0]:.2f} lakh")

# 8. Chart 1 — Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color="#4C72B0", alpha=0.7, edgecolors="white")
lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
plt.plot([lo, hi], [lo, hi], color="#C44E52", linestyle="--", label="Perfect prediction")
plt.title("Actual vs Predicted House Price")
plt.xlabel("Actual Price (₹ lakh)")
plt.ylabel("Predicted Price (₹ lakh)")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

# 9. Chart 2 — Price vs Area, bedrooms ke hisaab se
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="Area_sqft", y="Price_lakhs",
                hue="Bedrooms", palette="viridis", alpha=0.8)
plt.title("House Price vs Area (colour = Bedrooms)")
plt.xlabel("Area (sqft)")
plt.ylabel("Price (₹ lakh)")
plt.tight_layout()
plt.savefig("price_vs_area.png")
plt.close()

# 10. Results save karo
results = X_test.copy()
results["Actual_lakh"] = y_test.values
results["Predicted_lakh"] = y_pred.round(2)
results.to_csv("predictions.csv", index=False)
print("\nDone! Charts saved: actual_vs_predicted.png, price_vs_area.png")
print("Predictions saved: predictions.csv")
