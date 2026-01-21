import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


print("--- STARTING THE CODE ---")


data = pd.read_csv('Section-A-Q1-USA-Real-Estate-Dataset-realtor-data-Rev1.csv')

print("Data Loaded successfully.")
print(data)

print("Checking data types:")
print(data.dtypes)

print("Checking info:")
print(data.info())

print("First 3 rows:")
print(data.head(3))

print("Last 3 rows:")
print(data.tail(3))

print("Summary of Statistics:")
print(data.describe())


print("Shape of data:", data.shape)


bed = data['bed']

print('access the bed column')
print(bed)

house_size = data['house_size']

print('access the house_size column')
print(house_size)


mul_coll = data[['bed','bath','house_size']]

print('access bed and bath column')
print(mul_coll)


row1 = data.loc[1]

print('access row 1')
print(row1)

rows = data.loc[[0,1]]

print('access multiple rows')
print(rows)


rows4 = data.loc[[1, 3]]

print("#Selecting multiple rows using .loc")
print(rows4)
print()

row3 = data.loc[1:5]

print("#Selecting a slice of rows using .loc")
print(row3)

colum_8 = data.loc[:,'city']

print("#Selecting a single column using .loc")
print(colum_8)

colums_mul = data.loc[:,['brokered_by','bath']]

print("#Selecting multiple columns using .loc")
print(colums_mul)


second_row4 = data.loc[data['city'] == 'Sebastian']

print("#Conditional selection of rows using .loc (Sebastian)")
print(second_row4)


print("\n--- STARTING DATA CLEANING ---")
print("Filtering for New York state only...")

data = data[data['state'] == 'New York']

print("New shape after filtering for NY:", data.shape)

data.drop_duplicates(inplace=True)

print("Shape after dropping duplicates:", data.shape)
print("Removing outliers...")

Q1 = data['price'].quantile(0.25)
Q3 = data['price'].quantile(0.75)
IQR = Q3 - Q1
data = data[(data['price'] >= Q1 - 1.5 * IQR) & (data['price'] <= Q3 + 1.5 * IQR)]

print("Shape after removing outliers:", data.shape)


print("\n--- FEATURE ENGINEERING ---")

data['prev_sold_date'] = pd.to_datetime(data['prev_sold_date'])

data['sold_year'] = data['prev_sold_date'].dt.year

data['bed_bath_ratio'] = data['bed'] / (data['bath'] + 0.0001)

print("Added new columns: sold_year, bed_bath_ratio")
print(data.head())


print("\n--- MAKING GRAPHS ---")


plt.figure(figsize=(10, 6))

sns.histplot(data['price'], bins=50, color='blue', kde=True)

plt.title('Distribution of House Prices in New York')

plt.xlabel('Price ($)')

plt.ylabel('Count')

plt.grid(True)

plt.savefig('price_histogram.png') 

print("Graph 1 saved.")

plt.show()


plt.figure(figsize=(10, 6))

sns.scatterplot(x=data['house_size'], y=data['price'], alpha=0.5, color='green')

plt.title('House Size vs Price')

plt.xlabel('Size (sq ft)')

plt.ylabel('Price ($)')

plt.grid(True)

plt.savefig('size_vs_price.png')

print("Graph 2 saved.")

plt.show()


print("\n--- PREPARING MODEL ---")

X = data.drop(['price', 'prev_sold_date', 'status', 'street', 'brokered_by'], axis=1)
y = data['price']

print("Features (X):", X.columns)

print("Target (y): price")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training size:", X_train.shape)

print("Testing size:", X_test.shape)

num_features = ['bed', 'bath', 'acre_lot', 'house_size', 'sold_year', 'bed_bath_ratio']

cat_features = ['city', 'zip_code']


num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', max_categories=20))
])


preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ])


print("\n--- TRAINING MODELS ---")

print("Training Linear Regression...")

model_lr = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', LinearRegression())])
model_lr.fit(X_train, y_train)
y_pred_lr = model_lr.predict(X_test)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))

print("Linear Regression RMSE:", rmse_lr)



print("Training Random Forest... (this takes a sec)")

model_rf = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))])
model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print("Random Forest RMSE:", rmse_rf)


print("Training XGBoost...")

model_xgb = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', XGBRegressor(n_estimators=100, learning_rate=0.1, n_jobs=-1))])
model_xgb.fit(X_train, y_train)
y_pred_xgb = model_xgb.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
print("XGBoost RMSE:", rmse_xgb)

print("\n--- FINAL COMPARISON ---")

print(f"Linear Regression Error: {int(rmse_lr)}")

print(f"Random Forest Error:     {int(rmse_rf)}")

print(f"XGBoost Error:           {int(rmse_xgb)}")

r2 = r2_score(y_test, y_pred_xgb)
print(f"Best Model R2 Score: {r2:.4f}")

print("Plotting the final results...")

plt.figure(figsize=(10, 6))

sns.scatterplot(x=y_test, y=y_pred_xgb, alpha=0.3, color='purple')

plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)

plt.xlabel('Actual Price')

plt.ylabel('Predicted Price')

plt.title('Actual vs Predicted Prices (XGBoost)')

plt.grid(True)

plt.savefig('final_prediction_graph.png')

print("Final graph saved.")

plt.show()

print("\n--- CODE FINISHED ---")