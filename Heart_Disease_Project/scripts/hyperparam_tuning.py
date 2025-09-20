import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint

if __name__ == '__main__':
    preprocessor = joblib.load('models/preprocessor.pkl')
    df = pd.read_csv('data/heart_disease.csv')
    X = df.drop(columns=['target'])
    y = df['target']
    X_prep = preprocessor.transform(X)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_prep, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(random_state=42)
    param_dist = {
        'n_estimators': randint(50, 300),
        'max_depth': randint(2, 20),
        'max_features': ['sqrt', 'log2', None]
    }
    rs = RandomizedSearchCV(rf, param_distributions=param_dist, n_iter=20, cv=5, random_state=42, n_jobs=-1)
    rs.fit(X_train, y_train)
    joblib.dump(rs.best_estimator_, 'models/rf_optimized.pkl')
    print('RandomizedSearchCV complete. Best model saved as models/rf_optimized.pkl')
