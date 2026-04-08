# Unsupervised Learning — COVID-19 Symptom Clustering

## Dataset
**COVID-19 Symptoms and Presence** — Kaggle  
316,800 patients · 9 symptom features (binary)

## Algorithm
**K-Means Clustering** — K=3 (chosen via Elbow Method)

| Cluster | Label | Description |
|---------|-------|-------------|
| Mild / Asymptomatic | 🟢 | Few or no symptoms |
| Moderate Symptoms | 🟡 | Several symptoms present |
| Severe Symptoms | 🔴 | Most symptoms active |

## Files
```
unsupervised_covid/
├── Cleaned-Data.csv       # Dataset
├── Raw-Data.csv           # Raw dataset
├── train.py               # Train and save model
├── test.py                # Terminal test (0/1 input)
├── app.py                 # Flask web app
├── kmeans_model.pkl       # Saved K-Means model
├── features.pkl           # Feature list
├── cluster_names.pkl      # Cluster name mapping
├── cluster_colors.pkl     # Cluster color mapping
├── pca.pkl                # PCA for visualization
├── requirements.txt
├── static/
│   ├── elbow.png
│   ├── clusters.png
│   └── pca.png
└── templates/
    └── index.html
```

## How to Run

```bash
pip install -r requirements.txt
python train.py    # train model + save plots
python test.py     # test from terminal
python app.py      # web app → http://127.0.0.1:5000
```
