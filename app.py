from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model and encoder
with open("model/house_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    # Extract features from JSON
    try:
        size = float(data["size"])
        bedrooms = int(data["bedrooms"])
        bathrooms = int(data["bathrooms"])
        location = data["location"]
    except KeyError:
        return jsonify({"error": "Missing input"}), 400
    except ValueError:
        return jsonify({"error": "Invalid input type"}), 400

    # Encode location using saved encoder
    location_encoded = encoder.transform([[location]])

    # Combine numeric features with encoded location
    input_array = np.array([[size, bedrooms, bathrooms]])
    input_array = np.concatenate([input_array, location_encoded], axis=1)
    
    # Predict price
    prediction = model.predict(input_array)
    
    return jsonify({"predicted_price": float(prediction[0])})

if __name__ == "__main__":
    app.run(debug=True)