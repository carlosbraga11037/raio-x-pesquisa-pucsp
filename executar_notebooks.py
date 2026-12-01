from pathlib import Path
import nbformat
from nbclient import NotebookClient
r=Path(__file__).resolve().parent
for p in sorted(r.glob('0*.ipynb')):
    print('Executando',p.name,flush=True)
    n=nbformat.read(p,as_version=4)
    NotebookClient(n,timeout=1800,kernel_name='p2-projetos',resources={'metadata':{'path':str(r)}}).execute()
    nbformat.write(n,p)
print('Cinco notebooks concluídos.')
