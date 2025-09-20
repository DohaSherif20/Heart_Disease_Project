import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

if __name__ == '__main__':
    preprocessor = joblib.load('models/preprocessor.pkl')
    df = pd.read_csv('data/heart_disease.csv')
    X = df.drop(columns=['target'])
    y = df['target']
    X_prep = preprocessor.transform(X)

    inertias = []
    silhs = []
    K_range = range(2,8)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(X_prep)
        inertias.append(km.inertia_)
        silhs.append(silhouette_score(X_prep, labels))

    plt.figure()
    plt.plot(K_range, inertias, '-o')
    plt.xlabel('k'); plt.ylabel('Inertia'); plt.title('Elbow Method')
    plt.savefig('results/elbow.png')

    plt.figure()
    plt.plot(K_range, silhs, '-o')
    plt.xlabel('k'); plt.ylabel('Silhouette'); plt.title('Silhouette by k')
    plt.savefig('results/silhouette.png')

    Z = linkage(X_prep[:200], method='ward')
    plt.figure(figsize=(10, 5))
    dendrogram(Z, truncate_mode='level', p=5)
    plt.savefig('results/dendrogram.png')
    print('Clustering analysis done. Visuals saved in results/')
