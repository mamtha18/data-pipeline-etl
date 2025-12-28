import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

def extract_data(file_path):
    print("Extracting data...")
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    print("Columns found:", df.columns.tolist())
    return df

def transform_data(df):
    print("Transforming data...")

    # FIX: clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace('\ufeff', '')
    )

    num_cols = ['age', 'salary', 'experience']

    imputer = SimpleImputer(strategy='mean')
    df[num_cols] = imputer.fit_transform(df[num_cols])

    encoder = LabelEncoder()
    df['department'] = encoder.fit_transform(df['department'])

    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df

def load_data(df, output_path):
    print("Loading data...")
    df.to_csv(output_path, index=False)

def run_pipeline():
    input_path = "data/raw_data.csv"
    output_path = "data/processed_data.csv"

    df = extract_data(input_path)
    df = transform_data(df)
    load_data(df, output_path)

    print("ETL Pipeline Completed Successfully")

if __name__ == "__main__":
    run_pipeline()
