"""Raio X da pesquisa da PUC-SP — app Streamlit (opcional do P2).

Carrega a rede de temas já calculada pelo notebook 02 (resultados/app_temas.json),
sem recalcular nada. Mostra só temas e áreas: nenhuma pessoa aparece no app.

Executar, a partir da pasta do projeto:
    streamlit run app/app.py
"""
import json
import math
from pathlib import Path

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

ROOT = Path(__file__).resolve().parent.parent
DADOS = ROOT / "resultados" / "app_temas.json"
CORES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]

st.set_page_config(page_title="Raio X da pesquisa PUC-SP", layout="wide")


@st.cache_data
def carregar():
    d = json.loads(DADOS.read_text(encoding="utf8"))
    nos = pd.DataFrame(d["nos"]).set_index("tema")
    arestas = pd.DataFrame(d["arestas"])
    nomes = {int(k): v for k, v in d["nomes_comunidades"].items()}
    return nos, arestas, nomes, d["meta"]


@st.cache_resource
def grafo(_arestas, _nos):
    g = nx.Graph()
    g.add_nodes_from(_nos.index)
    for r in _arestas.itertuples(index=False):
        g.add_edge(r.u, r.v, weight=int(r.weight), jaccard=float(r.jaccard))
    return g


def nome_com(c, nomes):
    return nomes.get(int(c), f"Comunidade {int(c)} (sem nome editorial)")


def desenhar(g, nos, foco, peso_min):
    """Grafo interativo: cor = comunidade, tamanho = grau no recorte, espessura = coocorrências."""
    sub = g.subgraph(foco).copy()
    sub.remove_edges_from([(u, v) for u, v, d in sub.edges(data=True) if d["weight"] < peso_min])
    sub.remove_nodes_from([u for u in list(sub) if sub.degree(u) == 0 and u != foco[0]])
    net = Network(height="620px", width="100%", bgcolor="#ffffff", font_color="#222", cdn_resources="in_line")
    for u in sub:
        c = int(nos.loc[u, "comunidade"])
        net.add_node(u, label=u, color=CORES[c % len(CORES)], size=8 + 2 * sub.degree(u) ** 0.5,
                     title=f"Área: {nos.loc[u, 'area']}<br>Comunidade: {c}")
    for u, v, d in sub.edges(data=True):
        net.add_edge(u, v, width=1 + math.log1p(d['weight']),
                     title=f"Coocorrências: {d['weight']}; Jaccard {d['jaccard']:.3f}")
    components.html(net.generate_html(), height=640, scrolling=False)
    return sub


nos, arestas, nomes, meta = carregar()
g = grafo(arestas, nos)

st.title("Raio X da pesquisa da PUC-SP")
st.caption(
    "Rede de co-ocorrência de temas do OpenAlex (CC0, coleta de 15/10/2026), 2021–2025. "
    f"{meta['filtro']} Leitor: Pró-Reitoria de Pesquisa. "
    "O app mostra temas e áreas, nunca pessoas, e não ordena ninguém por produção, citação ou centralidade."
)

modo = st.sidebar.radio("Explorar por", ["Área", "Tema"])
peso_min = st.sidebar.slider("Peso mínimo da aresta no desenho (trabalhos em comum)", 1, 5, 2)
st.sidebar.markdown(
    "**Como ler**  \nCor = comunidade Louvain (Jaccard, semente 42).  \n"
    "Tamanho = grau no recorte desenhado.  \nEspessura = 1 + log(1 + coocorrências).  \n"
    "**Ponte** = tema com intermediação alta para o grau que tem (posição, não mérito)."
)

if modo == "Tema":
    tema = st.sidebar.selectbox("Tema", sorted(nos.index), index=sorted(nos.index).index(meta["tema_exemplo"]))
    info = nos.loc[tema]
    c = int(info["comunidade"])
    viz = sorted(g[tema], key=lambda v: -g[tema][v]["weight"])
    col1, col2, col3 = st.columns(3)
    col1.metric("Área do tema", info["area"])
    col2.metric("Comunidade", f"{c} · {int(info['tam_comunidade'])} temas")
    col3.metric("Temas vizinhos", len(viz))
    st.markdown(f"**Comunidade:** {nome_com(c, nomes)}")
    if info["ponte"]:
        st.info("Este tema está entre os 10% com maior intermediação para o seu grau: funciona como ponte entre grupos de temas.")
    tab = pd.DataFrame({
        "tema vizinho": viz,
        "área": [nos.loc[v, "area"] for v in viz],
        "mesma comunidade": [int(nos.loc[v, "comunidade"]) == c for v in viz],
        "trabalhos em comum": [g[tema][v]["weight"] for v in viz],
        "jaccard": [round(g[tema][v]["jaccard"], 3) for v in viz],
    })
    st.subheader("Áreas vizinhas")
    st.bar_chart(tab.groupby("área")["trabalhos em comum"].sum().sort_values(ascending=False))
    st.subheader("Rede do tema e dos seus vizinhos")
    desenhar(g, nos, [tema] + viz, peso_min)
    st.dataframe(tab, hide_index=True, width="stretch")
else:
    areas = nos["area"].value_counts()
    area = st.sidebar.selectbox("Área", list(areas.index))
    temas = nos.index[nos["area"].eq(area)].tolist()
    externas = []
    for u in temas:
        for v in g[u]:
            if nos.loc[v, "area"] != area:
                externas.append((u, v, nos.loc[v, "area"], g[u][v]["weight"]))
    ext = pd.DataFrame(externas, columns=["tema da área", "tema vizinho", "área vizinha", "trabalhos em comum"])
    coms = nos.loc[temas, "comunidade"].value_counts()
    col1, col2, col3 = st.columns(3)
    col1.metric("Temas da área", len(temas))
    col2.metric("Comunidades em que aparecem", len(coms))
    col3.metric("Ligações com outras áreas", len(ext))
    st.subheader("Comunidades da área")
    st.dataframe(pd.DataFrame({
        "comunidade": coms.index,
        "nome": [nome_com(x, nomes) for x in coms.index],
        "temas da área nela": coms.values,
    }), hide_index=True, width="stretch")
    st.subheader("Áreas vizinhas (soma de trabalhos em comum)")
    if len(ext):
        st.bar_chart(ext.groupby("área vizinha")["trabalhos em comum"].sum().sort_values(ascending=False).head(15))
        st.subheader("Pontes: temas da área que ligam a outras áreas")
        pontes = (ext.groupby("tema da área")
                  .agg(**{"áreas alcançadas": ("área vizinha", "nunique"), "trabalhos em comum": ("trabalhos em comum", "sum")})
                  .join(nos[["ponte"]].rename(columns={"ponte": "ponte estrutural"}))
                  .sort_values("áreas alcançadas", ascending=False).head(15).reset_index())
        st.dataframe(pontes, hide_index=True, width="stretch")
    else:
        st.write("Nenhuma ligação com temas de outras áreas no filtro usado.")
    st.subheader("Rede dos temas da área e das suas pontes")
    foco = temas + ext.loc[ext["trabalhos em comum"].ge(peso_min), "tema vizinho"].unique().tolist()
    if len(foco) > 250:
        st.caption(f"{len(foco)} temas no recorte; desenhando os 250 de maior grau para manter a leitura.")
        foco = sorted(foco, key=lambda u: -g.degree(u))[:250]
    desenhar(g, nos, foco, peso_min)

st.divider()
st.caption(
    "Limites: o OpenAlex cobre mal livros e periódicos em português, onde a PUC-SP é forte; temas são inferências do índice, não departamentos. "
    "Ausência de aresta não é ausência de relação. Detalhes no relatório (notebook 02, célula E02)."
)
