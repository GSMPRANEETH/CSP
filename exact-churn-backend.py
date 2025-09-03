from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

class CustomerChurnPredictor:
    def __init__(self):
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000,
                                                      class_weight='balanced', solver='liblinear'),
            'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(random_state=42, class_weight='balanced'),
            'Support Vector Machine': SVC(random_state=42, probability=True, class_weight='balanced')
        }

        # Define feature columns
        self.feature_columns = [
            'gender','SeniorCitizen','Partner','Dependents','tenure',
            'PhoneService','MultipleLines','InternetService','OnlineSecurity',
            'OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
            'StreamingMovies','Contract','PaperlessBilling','PaymentMethod',
            'MonthlyCharges','TotalCharges'
        ]

        # Placeholder for preprocessors
        self.preprocessors = {}

        # Generate and train
        self._create_sample_data()
        self._preprocess_and_train()

    def _create_sample_data(self):
        np.random.seed(42)
        n = 2000
        data = {
            'customerID': [f'CUST_{i:04d}' for i in range(n)],
            'gender': np.random.choice(['Male','Female'], n),
            'SeniorCitizen': np.random.choice([0,1], n, p=[0.84,0.16]),
            'Partner': np.random.choice(['Yes','No'], n, p=[0.48,0.52]),
            'Dependents': np.random.choice(['Yes','No'], n, p=[0.30,0.70]),
            'tenure': np.random.randint(0,73,n),
            'PhoneService': np.random.choice(['Yes','No'], n, p=[0.90,0.10]),
            'MultipleLines': np.random.choice(['Yes','No','No phone service'],n,p=[0.42,0.48,0.10]),
            'InternetService': np.random.choice(['DSL','Fiber optic','No'],n,p=[0.34,0.44,0.22]),
            'OnlineSecurity': np.random.choice(['Yes','No','No internet service'],n,p=[0.28,0.50,0.22]),
            'OnlineBackup': np.random.choice(['Yes','No','No internet service'],n,p=[0.34,0.44,0.22]),
            'DeviceProtection': np.random.choice(['Yes','No','No internet service'],n,p=[0.34,0.44,0.22]),
            'TechSupport': np.random.choice(['Yes','No','No internet service'],n,p=[0.29,0.49,0.22]),
            'StreamingTV': np.random.choice(['Yes','No','No internet service'],n,p=[0.38,0.40,0.22]),
            'StreamingMovies': np.random.choice(['Yes','No','No internet service'],n,p=[0.38,0.40,0.22]),
            'Contract': np.random.choice(['Month-to-month','One year','Two year'],n,p=[0.55,0.21,0.24]),
            'PaperlessBilling': np.random.choice(['Yes','No'], n, p=[0.59,0.41]),
            'PaymentMethod': np.random.choice(['Electronic check','Mailed check',
                                              'Bank transfer (automatic)','Credit card (automatic)'],
                                             n,p=[0.34,0.23,0.22,0.21])
        }
        base = np.random.uniform(18.25,118.75,n)
        data['MonthlyCharges'] = np.round(base,2)
        total = []
        for i in range(n):
            if data['tenure'][i]==0 and np.random.rand()<0.02:
                total.append(' ')
            elif data['tenure'][i]==0:
                total.append(data['MonthlyCharges'][i])
            else:
                total.append(round(data['MonthlyCharges'][i]*data['tenure'][i]*
                                   np.random.uniform(0.8,1.2),2))
        data['TotalCharges'] = total

        churn_prob = np.zeros(n)
        churn_prob += (np.array(data['Contract'])=='Month-to-month')*0.35
        churn_prob += (np.array(data['PaymentMethod'])=='Electronic check')*0.25
        churn_prob += (np.array(data['tenure'])<12)*0.30
        churn_prob += (np.array(data['InternetService'])=='Fiber optic')*0.20
        churn_prob += np.array(data['SeniorCitizen'])*0.15
        churn_prob -= (np.array(data['Partner'])=='Yes')*0.10
        churn_prob -= (np.array(data['Dependents'])=='Yes')*0.08
        churn_prob += np.random.uniform(0,0.25,n)
        churn_prob = np.clip(churn_prob,0,1)
        data['Churn'] = np.where(churn_prob>0.6,'Yes','No')

        self.raw_data = pd.DataFrame(data)

    def _preprocess_and_train(self):
        df = self.raw_data.copy()
        feat = self.feature_columns

        # Convert TotalCharges to numeric first
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

        # Determine numerical and categorical columns from features only
        num_cols = []
        cat_cols = []
        for c in feat:
            if df[c].dtype in ['int64', 'float64']:
                num_cols.append(c)
            else:
                cat_cols.append(c)

        # Store column lists
        self.preprocessors['num_cols'] = num_cols
        self.preprocessors['cat_cols'] = cat_cols

        # Impute numerical columns
        if num_cols:
            imp_num = SimpleImputer(strategy='median')
            df[num_cols] = imp_num.fit_transform(df[num_cols])
            self.preprocessors['imp_num'] = imp_num

        # Impute categorical columns  
        if cat_cols:
            imp_cat = SimpleImputer(strategy='most_frequent')
            df[cat_cols] = imp_cat.fit_transform(df[cat_cols])
            self.preprocessors['imp_cat'] = imp_cat

        # Label encode categorical features
        le = {}
        for c in cat_cols:
            vals = df[c].astype(str)
            le[c] = LabelEncoder().fit(vals)
            df[c] = le[c].transform(vals)
        self.preprocessors['label_encoders'] = le

        # Prepare X, y
        X = df[feat]
        y = LabelEncoder().fit_transform(df['Churn'])
        self.preprocessors['target_encoder'] = LabelEncoder().fit(df['Churn'])

        # Split
        xtr, xtt, ytr, ytt = train_test_split(X, y, test_size=0.2,
                                               random_state=42, stratify=y)

        # Scale for final
        mm = MinMaxScaler().fit(xtr)
        self.preprocessors['scaler_mm'] = mm
        xtr_mm = mm.transform(xtr)

        # Train all models
        self.trained_models = {}
        for name, m in self.models.items():
            m.fit(xtr_mm, ytr)
            self.trained_models[name] = m

    def preprocess_input(self, data_dict):
        df = pd.DataFrame([data_dict])
        
        # Convert TotalCharges to numeric
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Get stored column lists
        num_cols = self.preprocessors.get('num_cols', [])
        cat_cols = self.preprocessors.get('cat_cols', [])
        
        # Impute numerical columns
        if num_cols and 'imp_num' in self.preprocessors:
            df[num_cols] = self.preprocessors['imp_num'].transform(df[num_cols])
        
        # Impute categorical columns
        if cat_cols and 'imp_cat' in self.preprocessors:
            df[cat_cols] = self.preprocessors['imp_cat'].transform(df[cat_cols])
        
        # Label encode categorical features
        for c in cat_cols:
            if c in self.preprocessors['label_encoders']:
                enc = self.preprocessors['label_encoders'][c]
                try:
                    df[c] = enc.transform(df[c].astype(str))
                except ValueError:
                    # Handle unseen categories
                    df[c] = enc.transform([enc.classes_[0]])[0]
        
        # Scale
        X = df[self.feature_columns]
        return self.preprocessors['scaler_mm'].transform(X)

    def predict(self, data_dict):
        Xp = self.preprocess_input(data_dict)
        out = []
        for name, m in self.trained_models.items():
            p = m.predict(Xp)[0]
            prob = float(m.predict_proba(Xp)[0][1])
            
            out.append({
                'model': name,
                'prediction': int(p),
                'confidence': float(max(prob, 1-prob)),
                'churn_probability': prob
            })
        return out

# Init
print("Initializing predictor...")
predictor = CustomerChurnPredictor()
print("Predictor ready!")

# Load FE
try:
    with open('updated-ml-form.html', 'r', encoding='utf-8') as f:
        FORM_HTML = f.read()
except FileNotFoundError:
    FORM_HTML = "<h1>Form file not found</h1><p>Please ensure 'updated-ml-form.html' is in the same directory.</p>"

@app.route('/')
def home():
    return FORM_HTML

@app.route('/predict', methods=['POST'])
def predict_api():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        result = predictor.predict(data)
        return jsonify(result)
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.after_request
def add_cors(r):
    r.headers['Access-Control-Allow-Origin'] = '*'
    r.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    r.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    return r

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
