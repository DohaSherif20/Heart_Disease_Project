import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import pandas as pd

def run_pca(X, n_components=None):
    pca = PCA(n_components=n_components, random_state=42)
    Z = pca.fit_transform(X)
    return pca, Z

if __name__ == '__main__':
    preprocessor = joblib.load('models/preprocessor.pkl')
    df = pd.read_csv('data/heart_disease.csv')
    X = df.drop(columns=['target'])
    X_prep = preprocessor.transform(X)

    pca, Z = run_pca(X_prep)
    explained = pca.explained_variance_ratio_

    plt.figure()
    plt.plot(np.cumsum(explained))
    plt.xlabel('Number of components')
    plt.ylabel('Cumulative explained variance')
    plt.grid(True)
    plt.savefig('results/pca_cumulative_variance.png')

    y = df['target']
    plt.figure()
    plt.scatter(Z[:,0], Z[:,1], c=y, alpha=0.7)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('PCA - first two components')
    plt.savefig('results/pca_scatter.png')

    joblib.dump(pca, 'models/pca.pkl')
    print('PCA complete. Results saved.')
