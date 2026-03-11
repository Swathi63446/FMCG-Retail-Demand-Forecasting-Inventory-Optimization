from flask import Flask, render_template, request
import joblib
import pandas as pd
import datetime

app = Flask(__name__)

# Load the trained model and encoders into memory
model = joblib.load("inventory_model.pkl")
le_city = joblib.load("le_city.pkl")
le_store = joblib.load("le_store.pkl")
le_brand = joblib.load("le_brand.pkl")
le_category = joblib.load("le_category.pkl")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            # 1. Grab inputs from the HTML form
            date_str = request.form['date']
            city = request.form['city']
            store_format = request.form['store_format']
            category = request.form['category']
            brand = request.form['brand']

            # 2. Extract Month and DayOfWeek
            date_obj = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            month = date_obj.month
            day_of_week = date_obj.weekday()

            # 3. Convert text to numbers using the saved Encoders
            city_encoded = le_city.transform([city])[0]
            store_encoded = le_store.transform([store_format])[0]
            brand_encoded = le_brand.transform([brand])[0]
            category_encoded = le_category.transform([category])[0]

            # 4. Format the data for the model
            input_data = pd.DataFrame([[month, day_of_week, city_encoded, store_encoded, brand_encoded, category_encoded]],
                                      columns=['Month', 'DayOfWeek', 'City_Encoded', 'Store_Encoded', 'Brand_Encoded', 'Category_Encoded'])

            # 5. Predict and round to a whole unit
            predicted_units = model.predict(input_data)[0]
            prediction = int(round(predicted_units))
            
        except ValueError:
            prediction = "Error: Text input didn't match training data exactly. Check spelling (e.g., 'PepsiCo')."
        except Exception as e:
            prediction = f"Error: {e}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)