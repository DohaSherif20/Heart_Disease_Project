import joblib
from sklearn.pipeline import Pipeline

if __name__ == '__main__':
    preprocessor = joblib.load('models/preprocessor.pkl')
    clf = joblib.load('models/rf_optimized.pkl')
    pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
    joblib.dump(pipeline, 'models/final_model.pkl')
    print('Final pipeline exported to models/final_model.pkl')
