import os
import pandas as pd
from sklearn.datasets import fetch_openml


CSV_PATH = "data/credit.csv" 


def load_data():


    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)

    else:
        df = fetch_openml(data_id=1597,as_frame=True).frame

        df.to_csv(CSV_PATH,index=False)

    df["Class"] = df["Class"].astype(int)

    return df

def split_by_time(df):
    n = len(df)
    train_end = int(n * 0.6)  
    val_end = int(n * 0.8)

    train = df.iloc[:train_end]        
    val = df.iloc[train_end:val_end]    
    test = df.iloc[val_end:]            
    return train, val, test


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df.head()) 
    print(df["Class"].value_counts())
    train, val, test = split_by_time(df)
    print("TRAIN:", len(train), "συναλλαγές,", train["Class"].sum(), "απάτες")
    print("VAL:  ", len(val), "συναλλαγές,", val["Class"].sum(), "απάτες")
    print("TEST: ", len(test), "συναλλαγές,", test["Class"].sum(), "απάτες")