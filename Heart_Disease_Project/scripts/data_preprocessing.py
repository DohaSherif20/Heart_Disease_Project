import pandas as pd
import numpy as np
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

def load_data(path='data/heart_disease.csv'):
    df = pd.read_csv(path)
    return df

def build_preprocessing_pipeline(df, target_col='target'):
    numeric_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, cat_cols)
    ])

    return preprocessor, numeric_cols, cat_cols

if __name__ == '__main__':
    df = load_data()
    preprocessor, num_cols, cat_cols = build_preprocessing_pipeline(df)
    X = df.drop(columns=['target'])
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    np.save('models/X_train.npy', X_train_prep)
    np.save('models/X_test.npy', X_test_prep)
    np.save('models/y_train.npy', y_train)
    np.save('models/y_test.npy', y_test)
    print('Preprocessing complete. Artifacts saved in models/')
