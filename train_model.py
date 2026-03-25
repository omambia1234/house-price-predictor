import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import pickle

# Step 1: Create dataset
data = {
    "size": [50, 60, 70, 80, 100, 120],
    "bedrooms": [1, 2, 2, 3, 3, 4],
    "bathrooms": [1, 1, 2, 2, 3, 3],
    "location": ["A", "A", "B", "B", "C", "C"],
    "price": [50000, 60000, 65000, 80000, 95000, 120000]
}

df = pd.DataFrame(data)

# Step 2: Encode location column
# Replace sparse=False with sparse_output=False
encoder = OneHotEncoder(sparse_output=False)  

locations_encoded = encoder.fit_transform(df[["location"]])
locations_df = pd.DataFrame(locations_encoded, columns=encoder.get_feature_names_out(["location"]))
df = pd.concat([df.drop("location", axis=1), locations_df], axis=1)

# Step 3: Separate input and output
X = df.drop("price", axis=1)
y = df["price"]

# Step 4: Split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 5: Save model and encoder
with open("model/house_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("Advanced model and encoder saved!")