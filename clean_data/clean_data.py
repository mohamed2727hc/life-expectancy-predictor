import pandas as pd 
import numpy as np

data=pd.read_csv('Data/WHO.csv')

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

    # Average Primary School Enrollment
    data['PrimarySchoolEnrollment'] = np.round((data['PrimarySchoolEnrollmentMale'] + data['PrimarySchoolEnrollmentFemale']) / 2)
    data.drop(columns=['PrimarySchoolEnrollmentMale', 'PrimarySchoolEnrollmentFemale'], inplace=True)
    
    