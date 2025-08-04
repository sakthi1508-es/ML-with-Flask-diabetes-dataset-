from flask import Flask,render_template,request
import pickle
import numpy as np
import pandas as pd
 
app = Flask(__name__)

model = pickle.load(open('diabetes_modal.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])
def predict():
    input_features = [x for x in request.form.values()]
    
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
       'BMI', 'DiabetesPedigreeFunction', 'Age']
    
    input_df = pd.DataFrame([input_features],columns=columns)

    prediction = model.predict(input_df)

    output = "Diabetes" if prediction[0] == 1 else "Not Diabetes"

    return render_template('index.html',result=output )

if __name__ == "__main__":
    app.run(debug=True)

