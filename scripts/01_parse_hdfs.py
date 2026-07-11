"""Parsea el dataset HDFS usando Drain."""
from logparser.Drain import LogParser

# Configuración para HDFS
input_dir = 'data/raw/HDFS/'
output_dir = 'data/parsed/HDFS/'
log_file = 'HDFS.log'

# Formato del log HDFS
log_format = '<Date> <Time> <Pid> <Level> <Component>: <Content>'

# Expresiones regulares para preprocesamiento
# Estos patrones se reemplazan ANTES de buscar plantillas
regex = [
    r'blk_(|-)[0-9]+',          # block id
    r'(/|)([0-9]+\.){3}[0-9]+(:[0-9]+|)(:|)', # IP:port
]

# Hiperparámetros recomendados por LogPAI
st = 0.5    # Similarity threshold
depth = 4   # Profundidad del árbol

parser = LogParser(
    log_format,
    indir=input_dir,
    outdir=output_dir,
    depth=depth,
    st=st,
    rex=regex
)

print("Iniciando parsing de HDFS...")
parser.parse(log_file)
print(f"Parsing completo. Resultados en {output_dir}")