import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, chi2

if __name__ == '__main__':
    df = pd.read_csv('data/heart_disease.csv')
    X = df.drop(columns=['target'])
    y = df['target']

    preprocessor = joblib.load('models/preprocessor.pkl')
    X_prep = preprocessor.transform(X)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_prep, y)
    importances = rf.feature_importances_

    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=1000)
    selector = RFE(lr, n_features_to_select=10, step=1)
    selector.fit(X_prep, y)

    try:
        skb = SelectKBest(chi2, k=10)
        skb.fit(np.abs(X_prep), y)
        chi2_support = skb.get_support()
    except Exception:
        chi2_support = None

    joblib.dump({'rf_importances': importances, 'rfe_support': selector.support_}, 'models/feature_selection.pkl')
    print('Feature selection done. Artifacts saved in models/feature_selection.pkl')
