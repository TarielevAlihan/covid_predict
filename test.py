import joblib
import numpy as np

kmeans = joblib.load('kmeans_model.pkl')
features = joblib.load('features.pkl')
cluster_names = joblib.load('cluster_names.pkl')
cluster_colors = joblib.load('cluster_colors.pkl')

print("=" * 55)
print("  COVID-19 Symptom Clustering — Terminal Test")
print("=" * 55)
print("\nAnswer each symptom: 1 = Yes, 0 = No\n")

inputs = []
for feat in features:
    while True:
        try:
            val = int(input(f"  {feat} (0/1): "))
            if val in (0, 1):
                inputs.append(val)
                break
            else:
                print("  Enter 0 or 1.")
        except ValueError:
            print("  Enter 0 or 1.")

X = np.array(inputs).reshape(1, -1)
cluster = int(kmeans.predict(X)[0])
name = cluster_names[cluster]

print("\n" + "=" * 55)
print(f"  Predicted Cluster {cluster}: {name}")
print("=" * 55)
