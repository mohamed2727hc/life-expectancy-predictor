import pandas as pd
import numpy as np


def cleaning_the_data(data):
    # FertilityRate column
    data['FertilityRate'] = np.round(data['FertilityRate'].astype(float))
    impute = int(np.round(data['FertilityRate'].mean()))
    data['FertilityRate'] = data['FertilityRate'].fillna(impute)

    # Under15 column
    data['Under15'] = np.round(data['Under15'].astype(float))

    # Over60 column
    data['Over60'] = np.round(data['Over60'].astype(float))

    # ChildMortality column
    data['ChildMortality'] = np.round(data['ChildMortality'].astype(float))

    # CellularSubscribers column
    data['CellularSubscribers'] = np.round(data['CellularSubscribers'].astype(float))
    impute = int(np.round(data['CellularSubscribers'].mean()))
    data['CellularSubscribers'] = data['CellularSubscribers'].fillna(impute)

    # LiteracyRate column
    data['LiteracyRate'] = np.round(data['LiteracyRate'].astype(float))
    impute = int(np.round(data['LiteracyRate'].mean()))
    data['LiteracyRate'] = data['LiteracyRate'].fillna(impute)

    # GNI column
    data['GNI'] = np.round(data['GNI'].astype(float))
    impute = int(np.round(data['GNI'].mean()))
    data['GNI'] = data['GNI'].fillna(impute)

    # PrimarySchoolEnrollmentFemale column
    data['PrimarySchoolEnrollmentFemale'] = np.round(data['PrimarySchoolEnrollmentFemale'].astype(float))
    impute = int(np.round(data['PrimarySchoolEnrollmentFemale'].mean()))
    data['PrimarySchoolEnrollmentFemale'] = data['PrimarySchoolEnrollmentFemale'].fillna(impute)

    # PrimarySchoolEnrollmentMale column
    data['PrimarySchoolEnrollmentMale'] = np.round(data['PrimarySchoolEnrollmentMale'].astype(float))
    impute = int(np.round(data['PrimarySchoolEnrollmentMale'].mean()))
    data['PrimarySchoolEnrollmentMale'] = data['PrimarySchoolEnrollmentMale'].fillna(impute)
    

# ── Only runs when you execute this file directly (not on import) ──────────
if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = pd.read_csv(os.path.join(base_dir, 'Data', 'WHO.csv'))
    cleaning_the_data(data)
    print(data.head())