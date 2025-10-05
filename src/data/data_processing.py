import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_data(file_path):
    return pd.read_csv(file_path, sep=';', decimal=',', encoding='utf-8')

def feature_selection(df, features_to_drop):
    
    target_variable = df['Happiness score']
    features = df.drop(columns=features_to_drop)
    
    return target_variable, features

def missing_data_treatment(feature_df):
    imputer = SimpleImputer(strategy='median')
    inputed_feature_df = pd.DataFrame(imputer.fit_transform(feature_df), columns=feature_df.columns)
    return inputed_feature_df

def standard_scaler(feature_df):
    scaler = StandardScaler()
    scaled_feature_df = pd.DataFrame(scaler.fit_transform(feature_df), columns=feature_df.columns)
    return scaled_feature_df

def split_data(target, features):
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def main():
    
    # Carregar dataframe
    data_path = Path.cwd() / "data" / "processed" / "world_happiness_combined.csv"
    df = load_data(data_path)
    
    # Separar target e features (excluir Ranking e Happiness score também)
    target, features = feature_selection(df, ['Country', 'Regional indicator', 'Ranking'])
    
    # Tratar missing data
    features = missing_data_treatment(features)
    
    # Padronizar features
    features = standard_scaler(features)
    
    X_train, X_test, y_train, y_test = split_data(target, features)
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    main()
