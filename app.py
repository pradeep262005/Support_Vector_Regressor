from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

with open("svr_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        try:
            lat = float(request.form['lat'])
            lng = float(request.form['lng'])
            alt = float(request.form['alt'])

            features = np.array([[lat, lng, alt]])
            predicted_lap_time = model.predict(features)[0]

            return render_template("index.html", prediction=f"Predicted Lap Time: {predicted_lap_time:.2f} seconds")
        except Exception as e:
            return render_template("index.html", prediction=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)