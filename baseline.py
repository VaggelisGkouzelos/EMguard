import numpy as np                    
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
from data import load_data, split_by_time   
df = load_data()                       
train, val, test = split_by_time(df)   

y_val = val["Class"]                

y_pred = np.zeros(len(y_val), dtype=int)

print("Accuracy :", accuracy_score(y_val, y_pred))    
print("Recall   :", recall_score(y_val, y_pred))       
print("Precision:", precision_score(y_val, y_pred, zero_division=0))  
print("Confusion matrix:")
print(confusion_matrix(y_val, y_pred))