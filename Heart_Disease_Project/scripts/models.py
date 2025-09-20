import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score

if __name__ == '__main__':
    preprocessor = joblib.load('models/preprocessor.pkl')
    df = pd.read_csv('data/heart_disease.csv')
    X = df.drop(columns=['target'])
    y = df['target']

    X_prep = preprocessor.transform(X)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_prep, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        'logreg': LogisticRegression(max_iter=1000),
        'dt': DecisionTreeClassifier(random_state=42),
        'rf': RandomForestClassifier(n_estimators=200, random_state=42),
        'svc': SVC(probability=True, gamma='scale')
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        report = classification_report(y_test, y_pred, output_dict=True)
        results[name] = {'accuracy': acc, 'auc': auc, 'report': report}
        joblib.dump(model, f'models/{name}.pkl')

    joblib.dump(results, 'results/evaluation_metrics.pkl')
    print('Models trained and saved. Evaluation metrics saved.')
