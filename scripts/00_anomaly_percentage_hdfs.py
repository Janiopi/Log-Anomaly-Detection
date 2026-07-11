import pandas as pd

# Cargar el archivo
df = pd.read_csv('data/raw/HDFS/preprocessed/anomaly_label.csv')

# Contar la distribución de clases
print(df['Label'].value_counts())

# Ver el porcentaje de desbalanceo 
print("\nPercentage:")
print(df['Label'].value_counts(normalize=True) * 100)