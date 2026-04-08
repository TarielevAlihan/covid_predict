from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

kmeans = joblib.load('kmeans_model.pkl')
features = joblib.load('features.pkl')
cluster_names = joblib.load('cluster_names.pkl')
cluster_colors = joblib.load('cluster_colors.pkl')

df = pd.read_csv('Cleaned-Data.csv')

@app.route('/')
def index():
    samples = df[features].head(10).to_dict(orient='records')
    return render_template('index.html', samples=samples, features=features,
                           cluster_names=cluster_names)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        vals = [int(data[f]) for f in features]
        X = np.array(vals).reshape(1, -1)
        cluster = int(kmeans.predict(X)[0])
        return jsonify({
            'cluster': cluster,
            'label': cluster_names[cluster],
            'color': cluster_colors[cluster],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
