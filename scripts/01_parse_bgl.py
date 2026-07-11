"""Parsea el dataset BGL usando Drain."""
from logparser.Drain import LogParser

import pandas as pd

# Forzamos a que to_csv siempre tenga un escapechar por defecto
pd.DataFrame.to_csv = (lambda orig: lambda *args, **kwargs: 
    orig(*args, **{**kwargs, "escapechar": "\\"}))(pd.DataFrame.to_csv)

input_dir = 'data/raw/BGL/'
output_dir = 'data/parsed/BGL/'
log_file = 'BGL.log'

# Formato del log BGL (diferente al de HDFS)
log_format = '<Label> <Id> <Date> <Code1> <Time> <Code2> <Component1> <Component2> <Level> <Content>'

regex = [
    r'core\.\d+',           # core dumps
    r'(0x)?[0-9a-fA-F]{8,}', # hexadecimal addresses
    r'\.{2,}',              # multiple dots
]

st = 0.5
depth = 4

parser = LogParser(
    log_format,
    indir=input_dir,
    outdir=output_dir,
    depth=depth,
    st=st,
    rex=regex
)

print("Iniciando parsing de BGL...")
parser.parse(log_file)
print(f"Parsing completo. Resultados en {output_dir}")