from flask import Flask, request, render_template
import pickle
import numpy as np

# Load the trained model
model_path = 'model1.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)

# LabelEncoder sorts alphabetically, confirmed against training notebook:
#   education: 'Graduate' -> 0, 'Not Graduate' -> 1
#   self_employed: 'No' -> 0, 'Yes' -> 1
education_map = {'Graduate': 0, 'Not Graduate': 1}
self_employed_map = {'No': 0, 'Yes': 1}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Order MUST match model.feature_names_in_:
    # ['no_of_dependents', 'education', 'self_employed', 'income_annum',
    #  'loan_amount', 'loan_term', 'cibil_score', 'residential_assets_value',
    #  'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value']
    no_of_dependents = int(request.form['no_of_dependents'])
    education = education_map[request.form['education']]
    self_employed = self_employed_map[request.form['self_employed']]
    income_annum = float(request.form['income_annum'])
    loan_amount = float(request.form['loan_amount'])
    loan_term = float(request.form['loan_term'])
    cibil_score = int(request.form['cibil_score'])
    residential_assets_value = float(request.form['residential_assets_value'])
    commercial_assets_value = float(request.form['commercial_assets_value'])
    luxury_assets_value = float(request.form['luxury_assets_value'])
    bank_asset_value = float(request.form['bank_asset_value'])

    final_features = np.array([[
        no_of_dependents,
        education,
        self_employed,
        income_annum,
        loan_amount,
        loan_term,
        cibil_score,
        residential_assets_value,
        commercial_assets_value,
        luxury_assets_value,
        bank_asset_value
    ]])

    prediction = model.predict(final_features)
    # Confirmed from training notebook: loan_status LabelEncoder -> Approved=0, Rejected=1
    output = 'Approved' if prediction[0] == 0 else 'Rejected'

    return render_template('index.html', prediction_text='Loan Status: {}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)