# Raio X da pesquisa da PUC-SP — P2

> **Trabalho em grupo**, publicado no meu portfólio com crédito a toda a equipe. Análise de redes de 8.924 trabalhos da PUC-SP indexados no OpenAlex (2021–2025): coautoria, comunidades de temas, pontes entre áreas, parcerias internacionais, predição de links e aprendizado em grafos (embedding espectral e GCN comparada a baselines). O relatório completo não está aqui porque traz dados pessoais da equipe.


## Principais achados

| Achado | Número |
|---|---|
| A rede interna é um arquipélago | só 846 dos 5.888 IDs de autores PUC (14,4%) estão no maior grupo conectado |
| Poucas pontes seguram a rede | retirar 10 pontes reduz o maior grupo de 846 para 431 nós, contra 826,5 ao retirar 10 nós ao acaso |
| Tema em comum ainda não vira coautoria | de 12.926 pares Saúde × Ciências Sociais com tema em comum, só 267 (2,1%) têm coautoria |
| Internacionalização depende do denominador | Ciências Sociais: 249 trabalhos internacionais (6,3%); Medicina: 154 (18,0%) |
| Modelo complexo não é garantia | a GCN teve F1 macro de 0,231, abaixo dos 0,507 da regra "maioria dos vizinhos" |

![F1 macro da GCN comparada aos baselines](figuras/gcn.png)

Projeto Integrado: Redes Sociais e Marketing — CDIA, 4º período · FACEI · PUC-SP · 2026.2 · Prof. Dr. Rooney R. A. Coelho.

**Equipe:**

Carlos Calil Fontes · Alexander Haug · Carlos Braga · Pedro Carvalho · Luca


**Leitor escolhido:** Pró-Reitoria de Pesquisa.
**Pergunta própria:** Saúde e Ciências Sociais compartilham temas sem transformá-los em coautorias internas?

**Uso de IA:** TRAE, assistente baseado em GPT, e Claude (Anthropic) foram utilizados para ler os materiais, implementar o código, executar análises, revisar resultados e preparar o texto e a apresentação. Os resultados são calculados dos CSVs do kit; a revisão e a responsabilidade acadêmica são da equipe.

## Arquivos

| Arquivo | O que é |
|---|---|
| `01_auditoria.ipynb` | Auditoria da base e tabela de decisões (célula A01) |
| `02_colaboracao_temas_pontes.ipynb` | Coautoria interna, temas, comunidades, pontes e o HTML pyvis (célula E02) |
| `03_mundo_evolucao.ipynb` | Instituições, países e evolução 2021–2025 (célula M03) |
| `04_recomendacao_e_recorte.ipynb` | Autor × tema, predição de link e pergunta própria (célula R04) |
| `05_aprendizado_em_grafos.ipynb` | Embeddings + k-means × Louvain e GCN com baselines (célula G05) |
| `analise.py` | Funções chamadas pelos notebooks (sem rankings de pessoas) |
| `rede_interativa.html` | Rede de temas em pyvis; filtro e legenda dentro do HTML |
| `apresentacao.pdf` | Slides da apresentação (≈ 11 min) |
| `app/app.py` | App Streamlit (opcional) |
| `figuras/`, `resultados/` | Figuras estáticas e tabelas/JSON exportados pelos notebooks |

Os números da apresentação trazem entre colchetes a célula que os produziu (A01, E02, M03, R04, G05).

## Dados, fonte e licença

OpenAlex, CC0. Coleta feita pelo professor em **15/10/2026** (instituição I98466806, ROR 00sfmx060, anos 2021–2025). Não houve nova coleta.
PRIEM, J.; PIWOWAR, H.; ORR, R. *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts*. arXiv:2205.01833, 2022.

Os CSVs **não** vão no zip, conforme o enunciado. Para executar, copie `trabalhos.csv`, `autorias.csv` e `temas.csv` do kit (`kit/dados/`) para a pasta `dados/` deste projeto.

## Como executar

Python 3.12 ou 3.13. Na pasta do projeto:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name p2-projetos --display-name "Python P2"
python executar_notebooks.py        # roda os 5 notebooks do zero, na ordem
```

Ou abra cada notebook no Jupyter e use *Restart & Run All*, na ordem 01 a 05 (o 02 leva alguns minutos por causa da intermediação exata). No Colab, envie `analise.py` e a pasta `dados/` e rode as células na ordem. Sementes fixas: 42 (Louvain, amostras, predição) e 7, 42 e 2026 (GCN).

### App Streamlit (opcional)

![App Streamlit: comunidades, áreas vizinhas e grafo do tema](figuras/app_streamlit.png)

Depois de rodar o notebook 02 (que salva `resultados/app_temas.json`):

```bash
streamlit run app/app.py
```

O usuário escolhe uma área ou um tema e vê a comunidade, as áreas vizinhas, os temas-ponte e o grafo interativo. O app só lê o arquivo salvo, não recalcula nada, e mostra apenas temas e áreas — nenhuma pessoa.

## Decisões e limites

IDs de autor sem fusão por nome; flag PUC por autoria; exclusão de trabalhos com mais de 50 autores e dos tipos editorial/erratum/correction; candidatos a duplicata mantidos sem comprovação; temas com score ≥ 0,05; coautoria com peso inteiro; comunidades de temas com peso Jaccard. A tabela completa está no relatório e no notebook 01.

Mundo pequeno comparado com `configuration_model` simplificado (efeito registrado). Centralidades de autores só em distribuições anônimas, sem top 10. Intermediação exata. Embedding espectral de 16 dimensões; k-means com k do Louvain e um k alternativo. GCN de duas camadas com features estruturais; grafo 2021–2023 e rótulo 2024–2025 (tratamento de vazamento), três sementes e três baselines, com a condição sem separação temporal ao lado. Áreas raras agrupadas em "Outras". Nenhum tema entra como feature.

A conferência de idioma leu os títulos de 44 trabalhos (amostra estratificada, `resultados/auditoria_idioma_titulos.csv`), não o texto integral. A base não permite comprovar duplicatas, identidade pessoal, vínculo docente, produtividade, qualidade ou causa de mudanças de colaboração.

## Referências de métodos

Newman (2001), PNAS, doi:10.1073/pnas.98.2.404. Blondel et al. (2008), doi:10.1088/1742-5468/2008/10/P10008. Fortunato e Barthélemy (2007), doi:10.1073/pnas.0605965104. Qiu et al. (2018), doi:10.1145/3159652.3159706. Kipf e Welling (2017), arXiv:1609.02907. Liben-Nowell e Kleinberg (2003), doi:10.1145/956863.956972. Documentação: networkx.org, pandas.pydata.org, scikit-learn.org, pytorch.org, pyvis.readthedocs.io, docs.streamlit.io.
