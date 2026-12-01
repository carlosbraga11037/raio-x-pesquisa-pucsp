"""Análises reproduzíveis do P2. Dados: kit OpenAlex/PUC-SP, CC0."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import hashlib, json, re, unicodedata, copy
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'resultados'; OUT.mkdir(exist_ok=True)
FIG=ROOT/'figuras'; FIG.mkdir(exist_ok=True)
SEED=42
PUC='I98466806'
plt.rcParams.update({'figure.dpi':130,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})

def save(name,obj):
    (OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x)),encoding='utf8')
    return obj

def csv(name,df):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    return df

def norm(x):
    s=unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower()
    return re.sub(r'\W+',' ',s).strip()

def normname(x):
    return unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower()

def load():
    d=ROOT/'dados'
    if not d.exists(): d=ROOT.parent/'P2_kit'/'dados'
    if not d.exists(): raise FileNotFoundError('Copie os três CSVs originais do kit para dados/.')
    w=pd.read_csv(d/'trabalhos.csv'); a=pd.read_csv(d/'autorias.csv'); t=pd.read_csv(d/'temas.csv')
    return w,a,t

def audited():
    w,a,t=load()
    # Título repetido é candidato, não prova. Sem DOI nem versão, não fundir.
    w=w[~w.tipo.isin(['editorial','erratum','correction']) & w.n_autores.le(50)].copy()
    a=a[a.trabalho.isin(w.trabalho)].drop_duplicates(['trabalho','autor']).copy()
    t=t[t.trabalho.isin(w.trabalho)].drop_duplicates(['trabalho','tema']).copy()
    return w,a,t

def authors_graph(w,a,internal=True):
    aa=a[a.puc.eq(1)] if internal else a
    g=nx.Graph()
    g.add_nodes_from(sorted(aa.autor.dropna().unique()))
    for _,df in aa.groupby('trabalho',sort=True):
        ids=sorted(df.autor.dropna().unique())
        for u,v in combinations(ids,2):
            if g.has_edge(u,v): g[u][v]['weight']+=1
            else: g.add_edge(u,v,weight=1)
    for u,v in g.edges: g[u][v]['distance']=1/g[u][v]['weight']
    return g

def summary(g):
    cc=list(nx.connected_components(g)); biggest=max(cc,key=len,default=set())
    return dict(nos=len(g),arestas=g.number_of_edges(),densidade=nx.density(g),componentes=len(cc),isolados=len(list(nx.isolates(g))),maior_componente=len(biggest),fracao_maior=len(biggest)/max(len(g),1))

def main_topics(t):
    return t.sort_values(['trabalho','score','tema'],ascending=[True,False,True]).drop_duplicates('trabalho')

def labels(a,t):
    z=a[a.puc.eq(1)][['autor','trabalho']].drop_duplicates().merge(main_topics(t)[['trabalho','area','dominio']],on='trabalho')
    result={}; ties=0
    for author,d in z.groupby('autor'):
        c=Counter(d.area.dropna()); best=max(c.values(),default=0)
        candidates=sorted(k for k,v in c.items() if v==best)
        if not candidates: continue
        ties+=len(candidates)>1
        area=candidates[0]
        dom=d[d.area.eq(area)].dominio.mode()
        result[author]=(area,str(dom.iloc[0]) if len(dom) else 'Sem domínio')
    return result,ties

def ordenado(g):
    """Cópia do grafo com nós e arestas em ordem fixa. Sem isso, a ordem dos IDs (texto) muda a cada execução
    do Python e o Louvain e o modelo aleatório dão resultados diferentes mesmo com semente fixa."""
    h=nx.Graph(); h.add_nodes_from(sorted(g.nodes(data=True),key=lambda x:str(x[0])))
    h.add_edges_from(sorted(((min(u,v,key=str),max(u,v,key=str),d) for u,v,d in g.edges(data=True)),key=lambda e:(str(e[0]),str(e[1]))))
    return h

def parts(g,seed=42,resolution=1):
    if not g.number_of_edges(): return [{u} for u in sorted(g)]
    return sorted(nx.community.louvain_communities(ordenado(g),weight='weight',seed=seed,resolution=resolution),key=lambda c:(-len(c),min(c)))

def partmap(com): return {n:i for i,c in enumerate(com) for n in c}

def audit():
    w,a,t=load(); ww,aa,tt=audited()
    nam=a[['autor','nome']].drop_duplicates().copy(); nam['normalizado']=nam.nome.map(normname)
    amb=nam.groupby('normalizado').autor.nunique(); amb=amb[amb.gt(1)]
    ids_multi=nam.groupby('autor').normalizado.nunique()
    wn=w.assign(titulo_normalizado=w.titulo.map(norm)); repeated=wn.groupby('titulo_normalizado').filter(lambda d:len(d)>1)
    generic={'editorial','editorials','introduction','apresentacao','apresentacao do dossie','prefacio','preface','resenha','resenhas','contents','sumario','table of contents','erratum','correction'}
    candidates=repeated[~repeated.titulo_normalizado.isin(generic)]
    csv('titulos_repetidos_candidatos',candidates[['trabalho','titulo','ano','tipo','veiculo']])
    ranks=t.sort_values(['trabalho','score'],ascending=[True,False]).copy(); ranks['ordem']=ranks.groupby('trabalho').cumcount()+1
    csv('distribuicao_score',ranks.groupby('ordem').score.describe().reset_index())
    allg=authors_graph(w,a,False); intg=authors_graph(w,a)
    cutw=w[w.n_autores.le(50)]; cuta=a[a.trabalho.isin(cutw.trabalho)]
    stats={
      'trabalhos':len(w),'autorias':len(a),'temas_atribuicoes':len(t),'autores':a.autor.nunique(),'autores_puc':a[a.puc.eq(1)].autor.nunique(),
      'anos':w.ano.value_counts().sort_index().to_dict(),'tipos':w.tipo.value_counts().to_dict(),'idiomas':w.idioma.fillna('ausente').value_counts().to_dict(),
      'dominios':w.dominio.fillna('ausente').value_counts().to_dict(),'areas':w.area.fillna('ausente').value_counts().to_dict(),
      'sem_id_autor_trabalhos':int((~w.trabalho.isin(a.trabalho)).sum()),'sem_area':int(w.area.isna().sum()),'sem_idioma':int(w.idioma.isna().sum()),
      'mediana_autores':float(w.n_autores.median()),'autoria_unica':int(w.n_autores.eq(1).sum()),'mais_50':int(w.n_autores.gt(50).sum()),'com_100':int(w.n_autores.eq(100).sum()),
      'pares_total':int(sum(n*(n-1)//2 for n in a.groupby('trabalho').autor.nunique())),
      'pares_consorcios':int(sum(n*(n-1)//2 for k,n in a.groupby('trabalho').autor.nunique().items() if k in set(w[w.n_autores.gt(50)].trabalho))),
      'pares_pelo_metadado_n_autores':int(sum(n*(n-1)//2 for n in w.n_autores)),
      'autorias_sem_instituicao':int(a.instituicoes.isna().sum()),'nomes_multiplos_ids':len(amb),'ids_envolvidos':nam[nam.normalizado.isin(amb.index)].autor.nunique(),
      'nomes_puc_multiplos_ids':nam[nam.autor.isin(a[a.puc.eq(1)].autor.unique())].groupby('normalizado').autor.nunique().gt(1).sum(),
      'ids_multiplas_grafias_normalizadas':int(ids_multi.gt(1).sum()),'titulos_repetidos_trabalhos':len(repeated),'candidatos_por_regra_explicitada':len(candidates),'titulos_candidatos':candidates.titulo_normalizado.nunique(),
      'temas_distintos':t.tema.nunique(),'subareas':t.subarea.nunique(),'areas_temas':t.area.nunique(),'mediana_score':ranks.groupby('ordem').score.median().to_dict(),
      'puc_um_trabalho':int(a[a.autor.isin(a[a.puc.eq(1)].autor.unique())].groupby('autor').trabalho.nunique().eq(1).sum()),
      'redes_brutas':{'interna':summary(intg),'todos':summary(allg)},
      'redes_corte50':{'interna':summary(authors_graph(cutw,cuta)),'todos':summary(authors_graph(cutw,cuta,False))},
      'rede_final':summary(authors_graph(ww,aa)), 'trabalhos_final':len(ww),
      'hashes_csv':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT.parent/'P2_kit'/'dados' if (ROOT.parent/'P2_kit'/'dados').exists() else ROOT/'dados').glob('*.csv')},
    }
    # Sensibilidade das demais decisões; fusão de homônimos NÃO aplicada.
    excluded=w[w.tipo.isin(['editorial','erratum','correction'])]
    stats['excluidos_tipo']=excluded.tipo.value_counts().to_dict()
    fused=nx.relabel_nodes(intg,{u:normname(n) for u,n in a[['autor','nome']].drop_duplicates('autor').itertuples(index=False,name=None)},copy=True)
    fused.remove_edges_from(nx.selfloop_edges(fused)); stats['fusao_ingenua_sensibilidade']=summary(fused)
    decisions=pd.DataFrame([
      ['Nó','ID OpenAlex; não fundir nomes','Fusão por nome',f'{len(amb)} nomes ambíguos',f"Fusão ingênua: {len(intg)} → {len(fused)} nós; não prova identidade"],
      ['Consórcios','Excluir n_autores > 50; peso inteiro por trabalho','Sem corte / fracionário',f"{stats['mais_50']} trabalhos; {stats['pares_consorcios']/stats['pares_total']:.1%} dos pares",f"Todos: {allg.number_of_edges()} → {stats['redes_corte50']['todos']['arestas']} arestas; interna: {intg.number_of_edges()} → {stats['redes_corte50']['interna']['arestas']}"],
      ['Tipos','Excluir editorial, erratum e correction','Manter tudo',str(stats['excluidos_tipo']),f"Final: {len(ww)} trabalhos; {stats['rede_final']['arestas']} arestas internas"],
      ['Duplicatas','Manter candidatos sem comprovação de versão','Remover título repetido',f'{len(candidates)} candidatos pela lista genérica declarada','0 remoções por título; CSV para revisão'],
      ['Afiliação','puc=1 por trabalho','PUC em qualquer ano para todos os trabalhos',f"{stats['autorias_sem_instituicao']} autorias sem instituição",'Flags originais preservadas; não inferir docente'],
      ['Temas','score >= 0,05; Jaccard na rede de temas','Só principal / todos',str(stats['mediana_score']),f"{int(tt.score.ge(.05).sum())} atribuições selecionadas de {len(tt)}"],
      ['Cobertura','Descrever produção indexada; não produtividade','Generalizar para universidade inteira',f"{stats['sem_idioma']} sem idioma e {stats['sem_area']} sem área",'Sem correção automática nem inferência sobre pessoas']
    ],columns=['decisao','regra','alternativa','evidencia','efeito'])
    csv('decisoes',decisions)
    # Amostra de títulos para leitura linguística. Não é validação do idioma do texto integral.
    sample=w.groupby('idioma',group_keys=False).sample(n=5,random_state=42) if w.idioma.value_counts().min()>=5 else pd.concat([d.sample(min(5,len(d)),random_state=42) for _,d in w.groupby('idioma')])
    # Conferência linguística dos títulos lidos na preparação, com escopo explícito.
    title_lang=['pt','pt','indeterminado','indeterminado','indeterminado','indeterminado','de','en','pt','de','de','en','en','indeterminado','en','en','es','es','es','es','es','fr','fr','fr','fr','en','pt','pt','pt','hu','pt','id','it','it','it','pt','it','pt','pt','pt','pt','en','en','ru']
    if len(sample)==len(title_lang):
        check=sample[['trabalho','titulo','idioma']].copy();check['idioma_titulo_lido']=title_lang
        check['divergencia_titulo_metadado']=(check.idioma!=check.idioma_titulo_lido)&check.idioma_titulo_lido.ne('indeterminado')
        csv('auditoria_idioma_titulos',check)
        stats['amostra_idioma']={'n':len(check),'indeterminados':int(check.idioma_titulo_lido.eq('indeterminado').sum()),'divergencias_titulo':int(check.divergencia_titulo_metadado.sum()),'metodo':'Leitura linguística dos títulos da amostra estratificada, até 5 por idioma, seed 42. Não confirma idioma do texto integral; tradução de título pode divergir legitimamente.'}
    # Bipartido efetivo e teste de projeção ponderada em recorte de três trabalhos.
    ba=nx.Graph()
    for row in aa[aa.puc.eq(1)].itertuples():
        ba.add_node('W:'+row.trabalho,bipartite=0);ba.add_node('A:'+row.autor,bipartite=1);ba.add_edge('W:'+row.trabalho,'A:'+row.autor)
    stats['bipartido_trabalho_autor_interno']={'nos':len(ba),'arestas':ba.number_of_edges()}
    counts_w=aa[aa.puc.eq(1)].groupby('trabalho').autor.nunique();example_ids=counts_w[counts_w.ge(2)].head(3).index
    example_a=aa[aa.trabalho.isin(example_ids)]
    example_bp=nx.Graph()
    for row in example_a[example_a.puc.eq(1)].itertuples():example_bp.add_edge('W:'+row.trabalho,'A:'+row.autor)
    projection=nx.bipartite.weighted_projected_graph(example_bp,[u for u in example_bp if u.startswith('A:')])
    direct=authors_graph(ww,example_a)
    stats['teste_projecao_bipartida_ok']=all(direct[u[2:]][v[2:]]['weight']==d['weight'] for u,v,d in projection.edges(data=True)) and direct.number_of_edges()==projection.number_of_edges()
    save('01_auditoria',stats)
    return stats,decisions

def themes_graph(t,threshold=.05):
    t=t[t.score.ge(threshold)]
    g=nx.Graph(); g.add_nodes_from(sorted(t.tema.unique()))
    freq=t.groupby('tema').trabalho.nunique().to_dict()
    for _,d in t.groupby('trabalho'):
        for u,v in combinations(sorted(d.tema.unique()),2):
            if g.has_edge(u,v):g[u][v]['weight']+=1
            else:g.add_edge(u,v,weight=1)
    for u,v in g.edges:
        g[u][v]['jaccard']=g[u][v]['weight']/(freq[u]+freq[v]-g[u][v]['weight'])
        g[u][v]['distance']=1/g[u][v]['jaccard']
    return g

def measures(g,k=None,seed=42):
    b=nx.betweenness_centrality(g,k=k,seed=seed,weight='distance')
    return pd.DataFrame({'node':list(g),'grau':[g.degree(n) for n in g],
         'proximidade':[v for v in nx.closeness_centrality(g,distance='distance').values()],
         'intermediacao':[b[n] for n in g],'pagerank':[v for v in nx.pagerank(g,weight='weight').values()]})

def topology():
    w,a,t=audited(); g=authors_graph(w,a); lab,ties=labels(a,t)
    cc=max(nx.connected_components(g),key=len); h=g.subgraph(cc).copy()
    com=parts(g); cm=partmap(com)
    metrics=measures(h,None)
    # Não expor rankings ou identificadores pessoais em outputs.
    anonymous=metrics.drop(columns='node')
    csv('centralidades_distribuicao',anonymous)
    fig,ax=plt.subplots(1,2,figsize=(10,3.4))
    deg=np.array([d for _,d in g.degree]); vals,cnts=np.unique(deg[deg>0],return_counts=True)
    ax[0].loglog(vals,cnts,'ko',ms=3); ax[0].set(xlabel='Grau (> 0)',ylabel='Número de nós',title='Distribuição de grau; isolados fora do eixo log')
    ax[1].scatter(metrics.grau,metrics.intermediacao,s=12,alpha=.55,c='black'); ax[1].set(xlabel='Grau',ylabel='Intermediação ponderada',title='Posição de ponte não é produtividade')
    fig.tight_layout(); fig.savefig(FIG/'estrutura.png'); plt.close(fig)
    rand=nx.configuration_model([d for _,d in ordenado(h).degree],seed=42); rand=nx.Graph(rand);rand.remove_edges_from(nx.selfloop_edges(rand))
    hr=rand.subgraph(max(nx.connected_components(rand),key=len)).copy()
    # configuration_model simplificado muda graus: registrar.
    sensitivity=[]
    nodes=sorted(g)
    baseline=[cm[u] for u in nodes]
    for seed,res in [(42,1),(7,1),(42,.5),(42,1.5)]:
        cs=parts(g,seed,res); mm=partmap(cs)
        sensitivity.append(dict(semente=seed,resolucao=res,comunidades=len(cs),modularidade=nx.community.modularity(g,cs,weight='weight',resolution=res),nmi_com_base=nmi(baseline,[mm[u] for u in nodes]),desconexas=sum(not nx.is_connected(g.subgraph(c)) for c in cs)))
    csv('sensibilidade_comunidades',pd.DataFrame(sensitivity))
    shared=sorted(set(lab)&set(g)); area_nmi=nmi([lab[u][0] for u in shared],[cm[u] for u in shared])
    cross=pd.crosstab(pd.Series([cm[u] for u in shared],name='comunidade'),pd.Series([lab[u][0] for u in shared],name='area'))
    csv('comunidades_areas',cross.reset_index())
    bt=metrics.set_index('node').intermediacao
    bridge_score={u:bt[u]/max(h.degree(u),1) for u in h}
    chosen=sorted(bridge_score,key=lambda u:(-bridge_score[u],u))[:10]
    removed=h.copy();removed.remove_nodes_from(chosen)
    rng=np.random.default_rng(42); random_sizes=[]
    for i in range(100):
        z=h.copy();z.remove_nodes_from(rng.choice(sorted(h),10,replace=False));random_sizes.append(max(map(len,nx.connected_components(z))))
    cross_edges=sum(cm[u]!=cm[v] for u,v in g.edges)
    tg=themes_graph(t); tc=nx.community.louvain_communities(tg,weight='jaccard',seed=42);tc=sorted(tc,key=lambda c:(-len(c),min(c)))
    tm=partmap(tc); th=max(nx.connected_components(tg),key=len); thg=tg.subgraph(th).copy()
    tmetrics=measures(thg,None)
    csv('centralidades_temas',tmetrics.rename(columns={'node':'tema'}))
    meta=t.sort_values('score',ascending=False).drop_duplicates('tema').set_index('tema')
    reps=[]
    # Nomear seis comunidades de temas de maior tamanho; demais não nomeadas.
    for i,c in enumerate(tc[:6]):
        sub=t[t.tema.isin(c)&t.score.ge(.05)]
        counts=sub.groupby('tema').trabalho.nunique().sort_values(ascending=False)
        name=' / '.join(counts.head(2).index)
        ids=sorted(sub.trabalho.unique(),key=lambda x:(-float(sub[sub.trabalho.eq(x)].score.sum()),x))[:3]
        for wid in ids:
            row=w[w.trabalho.eq(wid)].iloc[0]
            reps.append(dict(comunidade=i,nome=name,n_temas=len(c),trabalho=wid,titulo=row.titulo))
    csv('comunidades_temas_exemplos',pd.DataFrame(reps))
    temas_nodes=sorted(tg)
    agreement=nmi([tm[u] for u in temas_nodes],[meta.loc[u,'area'] for u in temas_nodes])
    subagreement=nmi([tm[u] for u in temas_nodes],[meta.loc[u,'subarea'] for u in temas_nodes])
    tsense=[]
    for threshold in [0,.05,.1]:
        tsense.append(dict(score_min=threshold,**summary(themes_graph(t,threshold))))
    csv('sensibilidade_temas',pd.DataFrame(tsense))
    # Rede de temas salva para o app Streamlit (opcional): o app só lê este arquivo, sem recalcular.
    nomes_pt=['Literatura, cultura e psicanálise','Direito criminal e questões políticas','Linguística, educação e discurso','Trabalho e estudos de práticas sociais','Educação e pedagogia crítica','Raça, gênero e educação']
    tmx=tmetrics.set_index('node'); razao=(tmx.intermediacao/tmx.grau.clip(lower=1)); corte=razao[tmx.grau.gt(0)].quantile(.9)
    app_nos=[dict(tema=u,area=meta.loc[u,'area'],subarea=meta.loc[u,'subarea'],dominio=meta.loc[u,'dominio'],comunidade=int(tm[u]),tam_comunidade=len(tc[tm[u]]),
                  grau=int(tg.degree(u)),maior_componente=bool(u in th),intermediacao=float(tmx.intermediacao.get(u,0.0)),ponte=bool(u in th and tmx.grau.get(u,0)>0 and razao.get(u,0)>=corte and razao.get(u,0)>0)) for u in sorted(tg)]
    app_arestas=[dict(u=u,v=v,weight=int(d['weight']),jaccard=float(d['jaccard'])) for u,v,d in tg.edges(data=True)]
    exemplo=max(th,key=lambda u:(tg.degree(u),u))
    (OUT/'app_temas.json').write_text(json.dumps({'meta':{'filtro':'Temas com score ≥ 0,05; peso = trabalhos em comum; comunidades Louvain sobre Jaccard (semente 42).','tema_exemplo':exemplo,'ponte_criterio':'intermediação/grau no percentil 90 do maior componente temático'},
        'nomes_comunidades':{str(i):n for i,n in enumerate(nomes_pt)},'nos':app_nos,'arestas':app_arestas},ensure_ascii=False),encoding='utf8')
    # HTML autossuficiente pyvis: maior componente da rede temática, arestas >=2.
    from pyvis.network import Network
    visible=thg.copy();visible.remove_edges_from([(u,v) for u,v in visible.edges if visible[u][v]['weight']<2]);visible.remove_nodes_from(list(nx.isolates(visible)))
    net=Network(height='780px',width='100%',bgcolor='#ffffff',font_color='#222',cdn_resources='in_line',select_menu=True,filter_menu=True)
    colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f']
    for u in visible:
        net.add_node(u,label=u,title=f"Área: {meta.loc[u,'area']}<br>Comunidade: {tm[u]}<br>Tema público; tamanho = grau no recorte",color=colors[tm[u]%len(colors)],size=8+2*np.sqrt(visible.degree(u)))
    for u,v,d in visible.edges(data=True):net.add_edge(u,v,width=1+np.log1p(d['weight']),title=f"Coocorrências: {d['weight']}; Jaccard {d['jaccard']:.3f}")
    html=net.generate_html(); legend=f'<div style="padding:16px;font-family:Arial"><b>Mapa de temas — PUC-SP</b><p>Filtro: maior componente temático; score ≥ 0,05; arestas com pelo menos 2 trabalhos; isolados removidos. {len(visible)} nós, {visible.number_of_edges()} arestas. Cor = comunidade Louvain da rede temática original; tamanho = grau neste recorte; espessura = 1 + log(1 + coocorrências). Comunidades calculadas com Jaccard. Use os menus para explorar. Não representa a produção completa da universidade.</p></div>'
    html=html.replace('<body>','<body>'+legend);(ROOT/'rede_interativa.html').write_text(html,encoding='utf8')
    res={**summary(g),'maior_distancia_media':nx.average_shortest_path_length(h),'maior_diametro':nx.diameter(h),'maior_agrupamento':nx.average_clustering(h),
         'aleatorio':{'nos':len(hr),'arestas':hr.number_of_edges(),'distancia_media':nx.average_shortest_path_length(hr),'diametro':nx.diameter(hr),'agrupamento':nx.average_clustering(hr),'graus_alterados':sum(dict(h.degree)[u]!=dict(rand.degree)[i] for i,u in enumerate(h))},
         'comunidades':len(com),'modularidade':nx.community.modularity(g,com,weight='weight'),'nmi_areas':area_nmi,'rotulos_empate':ties,
         'comunidades_temas':len(tc),'temas':summary(tg),'nmi_temas_areas':agreement,'nmi_temas_subareas':subagreement,'temas_comunidades_nao_nomeadas':max(0,len(tc)-6),
         'arestas_entre_comunidades':cross_edges,'resiliencia_10_pontes':max(map(len,nx.connected_components(removed))),'resiliencia_10_aleatorios_media':float(np.mean(random_sizes)),'resiliencia_10_aleatorios_dp':float(np.std(random_sizes)),
         'html_nos':len(visible),'html_arestas':visible.number_of_edges()}
    save('02_estrutura',res)
    return res,pd.DataFrame(sensitivity),pd.DataFrame(tsense),pd.DataFrame(reps)

def splitpipes(x):return set(str(x).split('|')) if pd.notna(x) and str(x) else set()

def partner_work(a):
    inst={};countries={}; names={}; icountry={}
    for wid,d in a.groupby('trabalho'):
        inst[wid]=set().union(*(splitpipes(x) for x in d.instituicoes))
        countries[wid]=set().union(*(splitpipes(x) for x in d.paises))
        for row in d.itertuples():
            ii=str(row.instituicoes).split('|') if pd.notna(row.instituicoes) else []
            nn=str(row.nomes_instituicoes).split('|') if pd.notna(row.nomes_instituicoes) else []
            names.update(zip(ii,nn))
            pp=splitpipes(row.paises)
            for iid in ii:icountry.setdefault(iid,set()).update(pp)
    return inst,countries,names,icountry

def collaboration_fractions(w,a):
    inst,countries,_,_=partner_work(a)
    ext=set(a[a.puc.eq(0)].trabalho); known=set(a.trabalho)
    den=len(set(w.trabalho)&known)
    foreign={k for k,v in countries.items() if v-{'BR'}}
    return dict(denominador=den,externos=len(set(w.trabalho)&ext),internacionais=len(set(w.trabalho)&foreign),fracao_externa=len(set(w.trabalho)&ext)/max(den,1),fracao_internacional=len(set(w.trabalho)&foreign)/max(den,1))

def world_time():
    w,a,t=audited();inst,countries,names,icountry=partner_work(a)
    gi=nx.Graph();bp=nx.Graph();bc=nx.Graph();gp=nx.Graph()
    for wid,ids in inst.items():
        bp.add_node('W:'+wid,bipartite=0)
        for iid in ids:bp.add_node('I:'+iid,bipartite=1);bp.add_edge('W:'+wid,'I:'+iid)
        for u,v in combinations(sorted(ids),2):
            if gi.has_edge(u,v):gi[u][v]['weight']+=1
            else:gi.add_edge(u,v,weight=1)
    for wid,cs in countries.items():
        for c in cs:bc.add_node('P:'+c,bipartite=1);bc.add_node('W:'+wid,bipartite=0);bc.add_edge('W:'+wid,'P:'+c)
        gp.add_nodes_from(cs)
        for u,v in combinations(sorted(cs),2):
            if gp.has_edge(u,v):gp[u][v]['weight']+=1
            else:gp.add_edge(u,v,weight=1)
    pr=nx.pagerank(gi,weight='weight'); communities=parts(gi);cm=partmap(communities)
    rows=[]
    for iid in gi:
        if iid==PUC:continue
        rows.append(dict(instituicao=names.get(iid,iid),id=iid,paises='|'.join(sorted(icountry.get(iid,set()))),classificacao='internacional' if icountry.get(iid,set())-{'BR'} else ('nacional' if 'BR' in icountry.get(iid,set()) else 'sem_país'),grau=gi.degree(iid),grau_ponderado=gi.degree(iid,weight='weight'),pagerank=pr[iid],comunidade=cm[iid],trabalhos_com_puc=gi.get_edge_data(PUC,iid,default={}).get('weight',0)))
    partner=pd.DataFrame(rows).sort_values('trabalhos_com_puc',ascending=False);csv('instituicoes',partner)
    cs=Counter(c for v in countries.values() for c in v if c!='BR');countrydf=pd.DataFrame(cs.most_common(),columns=['pais','trabalhos']);csv('paises',countrydf)
    foreign={k for k,v in countries.items() if v-{'BR'}}
    ar=w.assign(internacional=w.trabalho.isin(foreign)).groupby('area',dropna=False).internacional.agg(['sum','count','mean']).reset_index();csv('internacional_por_area',ar)
    tp=t[t.score.ge(.05)].assign(internacional=lambda d:d.trabalho.isin(foreign)).groupby('tema').internacional.agg(['sum','count','mean']).reset_index();csv('internacional_por_tema',tp)
    years=[];prevcom=None; matches=[]
    for year,dw in w.groupby('ano',sort=True):
        da=a[a.trabalho.isin(dw.trabalho)];g=authors_graph(dw,da);co=parts(g)
        years.append(dict(ano=int(year),trabalhos=len(dw),**summary(g),modularidade=nx.community.modularity(g,co,weight='weight') if g.number_of_edges() else 0,**collaboration_fractions(dw,da)))
        # Emparelhamento máximo de comunidades não triviais por Jaccard, limiar .1.
        active=[c for c in co if len(c)>=3]
        if prevcom is not None:
            jg=nx.Graph()
            for i,x in enumerate(prevcom):
                for j,y in enumerate(active):
                    jac=len(x&y)/len(x|y)
                    if jac>=.1:jg.add_edge(('a',i),('b',j),weight=jac)
            mm=nx.max_weight_matching(jg,weight='weight')
            matches.append(dict(de=int(year)-1,para=int(year),comunidades_previas=len(prevcom),comunidades_atuais=len(active),pares=len(mm),sem_par_anteriores=len(prevcom)-len(mm),sem_par_atuais=len(active)-len(mm),jaccard_medio=float(np.mean([jg[u][v]['weight'] for u,v in mm])) if mm else 0,possiveis_fusoes=sum(jg.degree(('b',j))>1 for j in range(len(active)) if ('b',j) in jg)))
        prevcom=active
    ydf=csv('evolucao',pd.DataFrame(years));csv('persistencia_comunidades',pd.DataFrame(matches))
    fig,ax=plt.subplots(1,2,figsize=(10,3.3));ax[0].plot(ydf.ano,ydf.fracao_maior,'ko-');ax[0].set(title='Maior componente / autores do ano',xlabel='Ano',ylabel='Fração')
    ax[1].plot(ydf.ano,ydf.fracao_externa,'ko-',label='Externa');ax[1].plot(ydf.ano,ydf.fracao_internacional,'ks--',label='Internacional');ax[1].set(xlabel='Ano',ylabel='Fração de trabalhos com autoria conhecida');ax[1].legend();fig.tight_layout();fig.savefig(FIG/'evolucao.png');plt.close(fig)
    bw,ba,bt=load();bi,bc0,_,_=partner_work(ba)
    res={'instituicoes_parceiras':len(set().union(*inst.values())-{PUC}),'paises_parceiros':len(cs),'bipartido_instituicoes':summary(bp),'bipartido_paises':summary(bc),'rede_instituicoes':summary(gi),'rede_paises':summary(gp),'comunidades_instituicoes':len(communities),**collaboration_fractions(w,a),'bruto':dict(instituicoes=len(set().union(*bi.values())-{PUC}),paises=len(set().union(*bc0.values())-{'BR'}),**collaboration_fractions(bw,ba)), 'sem_instituicao_final':int(a.instituicoes.isna().sum()),'nota_paises':'Se autoria possui múltiplas instituições e países, o CSV não alinha instituição a país; classificação pode ser ambígua.'}
    save('03_mundo_tempo',res);return res,ydf,partner.head(15),countrydf.head(10),ar

def author_theme(a,t):
    z=a[a.puc.eq(1)][['trabalho','autor']].merge(t[t.score.ge(.05)][['trabalho','tema']],on='trabalho').drop_duplicates(['trabalho','autor','tema'])
    bp=nx.Graph();g=nx.Graph(); g.add_nodes_from(sorted(a[a.puc.eq(1)].autor.unique()))
    for (author,theme),d in z.groupby(['autor','tema']):bp.add_node('A:'+author,bipartite=0);bp.add_node('T:'+theme,bipartite=1);bp.add_edge('A:'+author,'T:'+theme,weight=len(d))
    for _,d in z.groupby('tema'):
        for u,v in combinations(sorted(d.autor.unique()),2):
            if g.has_edge(u,v):g[u][v]['weight']+=1
            else:g.add_edge(u,v,weight=1)
    return bp,g

def recommend():
    w,a,t=audited(); g=authors_graph(w,a);bp,sim=author_theme(a,t);lab,_=labels(a,t)
    opportunities=sum(not g.has_edge(u,v) for u,v in sim.edges)
    dompairs=Counter(tuple(sorted([lab[u][1],lab[v][1]])) for u,v in sim.edges if u in lab and v in lab and not g.has_edge(u,v))
    csv('oportunidades_dominios',pd.DataFrame([{'dominio_1':k[0],'dominio_2':k[1],'pares':v} for k,v in dompairs.most_common()]))
    early=w[w.ano.le(2023)];later=w[w.ano.ge(2024)];ea=a[a.trabalho.isin(early.trabalho)];la=a[a.trabalho.isin(later.trabalho)]
    eg=authors_graph(early,ea);lg=authors_graph(later,la)
    # Universo elegível: autores que já existem no período de treino; nenhum dado futuro na escolha.
    scores=Counter()
    for u in sorted(eg):
        for x,y in combinations(sorted(eg.neighbors(u)),2):
            if not eg.has_edge(x,y):scores[(x,y)]+=1
    ranked=sorted(scores,key=lambda p:(-scores[p],p))
    k=min(100,len(ranked));chosen=ranked[:k];hits=sum(lg.has_edge(*p) for p in chosen)
    rng=np.random.default_rng(42); nodes=sorted(eg); randoms=[];random_pairs=[]
    for repeat in range(100):
        pairs=set()
        while len(pairs)<k:
            u,v=sorted(rng.choice(nodes,2,replace=False))
            if not eg.has_edge(u,v):pairs.add((u,v))
        randoms.append(sum(lg.has_edge(*p) for p in pairs)/max(k,1))
        if repeat==0:random_pairs=sorted(pairs)
    # Exemplos por áreas, sem nomes nem ranking de pessoas.
    examples=[]
    for u,v in chosen[:5]:examples.append({'area_1':lab.get(u,('Sem área',))[0],'area_2':lab.get(v,('Sem área',))[0],'virou_coautoria':lg.has_edge(u,v)})
    csv('exemplos_estruturais_links',pd.DataFrame(examples))
    # Pergunta própria: a proximidade temática Saúde × Ciências Sociais tem correspondência em coautoria?
    target={'Health Sciences','Social Sciences'}
    def is_cross(u,v):return u in lab and v in lab and {lab[u][1],lab[v][1]}==target
    thematic=sum(is_cross(u,v) for u,v in sim.edges); collaborative=sum(is_cross(u,v) for u,v in g.edges)
    both=sum(is_cross(u,v) and g.has_edge(u,v) for u,v in sim.edges)
    future_new=sum(u in eg and v in eg and not eg.has_edge(u,v) for u,v in lg.edges)
    res={'bipartido_autor_tema':summary(bp),'similaridade':summary(sim),'pares_tematicos_sem_coautoria':opportunities,'sobreposicao_arestas':sim.number_of_edges()-opportunities,'k':k,'acertos':hits,'precisao_k':hits/max(k,1),'aleatorio_media':float(np.mean(randoms)),'aleatorio_dp':float(np.std(randoms)),'candidatos_dois_saltos':len(ranked),'novas_arestas_futuras_elegiveis':future_new,'grafo_treino':summary(eg),'grafo_futuro':summary(lg),'pergunta_propria':{'pergunta':'Saúde e Ciências Sociais compartilham temas sem transformá-los em coautorias internas?','pares_tematicos_cruzados':thematic,'coautorias_cruzadas':collaborative,'intersecao':both,'oportunidades':thematic-both,'fracao_coautoria_entre_tematicos':both/max(thematic,1)}}
    save('04_recomendacao',res);return res,pd.DataFrame(examples)

def learning():
    from scipy.sparse import eye, diags
    from scipy.sparse.linalg import eigsh
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler,LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import silhouette_score,accuracy_score,f1_score,confusion_matrix,recall_score
    import torch
    torch.set_num_threads(2)
    w,a,t=audited();g=authors_graph(w,a);h=g.subgraph(max(nx.connected_components(g),key=len)).copy();nodes=sorted(h)
    adj=nx.to_scipy_sparse_array(h,nodelist=nodes,weight='weight',dtype=float,format='csr')
    degree=np.asarray(adj.sum(1)).ravel();inv=1/np.sqrt(np.maximum(degree,1));lap=eye(len(nodes))-diags(inv)@adj@diags(inv)
    vals,vec=eigsh(lap,k=17,which='SM',v0=np.random.default_rng(42).normal(size=len(nodes)),tol=1e-7)
    order=np.argsort(vals);emb=vec[:,order[1:17]]
    com=parts(h);cm=partmap(com);cl=[cm[u] for u in nodes]; rows=[]
    ks=sorted(set([len(com),max(2,len(com)//2)]))
    for k in ks:
        pred=KMeans(n_clusters=k,random_state=42,n_init=20).fit_predict(emb)
        rows.append(dict(k=k,nmi=nmi(cl,pred),ari=ari(cl,pred),silhueta=silhouette_score(emb,pred)))
    csv('embeddings_comparacao',pd.DataFrame(rows))
    lab,_=labels(a,t); pca=PCA(n_components=2,random_state=42).fit_transform(emb)
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].scatter(pca[:,0],pca[:,1],c=cl,cmap='tab20',s=10);ax[0].set(title='PCA do embedding: Louvain',xlabel='PC1',ylabel='PC2')
    ars=sorted(set(lab[u][0] for u in nodes if u in lab));ac={v:i for i,v in enumerate(ars)}
    ax[1].scatter(pca[:,0],pca[:,1],c=[ac.get(lab.get(u,('Sem área',))[0],-1) for u in nodes],cmap='tab20',s=10);ax[1].set(title='PCA do embedding: área predominante',xlabel='PC1',ylabel='PC2');fig.tight_layout();fig.savefig(FIG/'embeddings.png');plt.close(fig)
    # Fronteiras: entropia de comunidades na vizinhança, descrição agregada por área.
    boundary=[]
    for u in nodes:
        c=Counter(cm[v] for v in h[u]);p=np.array(list(c.values()))/max(sum(c.values()),1)
        boundary.append((float(-sum(p*np.log2(p))),lab.get(u,('Sem área',))[0]))
    csv('fronteiras_areas',pd.DataFrame(boundary,columns=['entropia','area']).groupby('area').entropia.agg(['count','mean','max']).reset_index())
    # Duas condições com exatamente o mesmo universo e splits: grafo 2021–23; rótulo todo período vs 2024–25.
    ew=w[w.ano.le(2023)];ea=a[a.trabalho.isin(ew.trabalho)];et=t[t.trabalho.isin(ew.trabalho)]
    fw=w[w.ano.ge(2024)];fa=a[a.trabalho.isin(fw.trabalho)];ft=t[t.trabalho.isin(fw.trabalho)]
    eg=authors_graph(ew,ea);flab,fties=labels(fa,ft);alab,aties=labels(a,t)
    eligible=sorted(u for u in eg if eg.degree(u)>0 and u in flab and u in alab)
    counts=Counter(flab[u][0] for u in eligible)
    # Áreas <20 autores no rótulo futuro agrupadas em Outras; mesmos nomes de classe nas duas condições.
    keep={k for k,v in counts.items() if v>=20}
    target=[flab[u][0] if flab[u][0] in keep else 'Outras' for u in eligible]
    oldtarget=[alab[u][0] if alab[u][0] in keep else 'Outras' for u in eligible]
    # Todos os nós de grafo treino; loss e métricas somente elegíveis.
    gn=sorted(eg);idx={u:i for i,u in enumerate(gn)};selected=np.array([idx[u] for u in eligible]);gg=eg
    ad=nx.to_scipy_sparse_array(gg,nodelist=gn,weight=None,dtype=np.float32,format='csr')
    plus=ad+eye(len(gn),dtype=np.float32);di=np.asarray(plus.sum(1)).ravel()**(-.5);an=diags(di)@plus@diags(di)
    coo=an.tocoo();at=torch.sparse_coo_tensor(torch.tensor(np.vstack([coo.row,coo.col]),dtype=torch.long),torch.tensor(coo.data,dtype=torch.float32),(len(gn),len(gn))).coalesce()
    raw=np.array([[np.log1p(gg.degree(u)),np.log1p(gg.degree(u,weight='weight')),nx.clustering(gg,u),np.mean([gg.degree(v) for v in gg[u]]) if gg.degree(u) else 0] for u in gn],dtype=np.float32)
    encoder=LabelEncoder().fit(sorted(set(target+oldtarget))); future=encoder.transform(target);past=encoder.transform(oldtarget)
    nclass=len(encoder.classes_);allrows=[];allrec=[];cms={}
    class GCN(torch.nn.Module):
        def __init__(self):
            super().__init__();self.l1=torch.nn.Linear(4,32);self.l2=torch.nn.Linear(32,nclass)
        def forward(self,x):
            z=torch.relu(self.l1(torch.sparse.mm(at,x)));z=torch.nn.functional.dropout(z,p=.3,training=self.training)
            return self.l2(torch.sparse.mm(at,z))
    for seed in [7,42,2026]:
        train,temp=train_test_split(np.arange(len(eligible)),test_size=.4,stratify=future,random_state=seed)
        valid,test=train_test_split(temp,test_size=.5,stratify=future[temp],random_state=seed)
        for condition,yy in [('sem_separacao_temporal_rotulo',past),('com_separacao_temporal_rotulo',future)]:
            np.random.seed(seed);torch.manual_seed(seed)
            scaler=StandardScaler().fit(raw[selected[train]]);features=scaler.transform(raw).astype(np.float32);x=torch.tensor(features)
            y=torch.tensor(yy,dtype=torch.long);maj=Counter(yy[train]).most_common(1)[0][0]
            predictions={'maioria':np.full(len(test),maj)}
            trmap={eligible[j]:int(yy[j]) for j in train}; neigh=[]
            for j in test:
                c=Counter(trmap[v] for v in gg[eligible[j]] if v in trmap)
                neigh.append(sorted(c,key=lambda k:(-c[k],k))[0] if c else maj)
            predictions['maioria_vizinhos_treino']=np.array(neigh)
            lr=LogisticRegression(max_iter=2000,class_weight='balanced',random_state=seed).fit(features[selected[train]],yy[train]);predictions['logistica']=lr.predict(features[selected[test]])
            model=GCN();opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.0005)
            cnt=np.bincount(yy[train],minlength=nclass);weights=torch.tensor(len(train)/(nclass*np.maximum(cnt,1)),dtype=torch.float32)
            best=-1;state=None;bestepoch=0;patience=0
            for epoch in range(1,301):
                model.train();opt.zero_grad();out=model(x)
                loss=torch.nn.functional.cross_entropy(out[selected[train]],y[train],weight=weights);loss.backward();opt.step()
                model.eval()
                with torch.no_grad():pv=model(x)[selected[valid]].argmax(1).numpy()
                f=f1_score(yy[valid],pv,labels=np.arange(nclass),average='macro',zero_division=0)
                if f>best+1e-6:best=f;state=copy.deepcopy(model.state_dict());bestepoch=epoch;patience=0
                else:patience+=1
                if patience>=40:break
            model.load_state_dict(state);model.eval()
            with torch.no_grad():predictions['GCN']=model(x)[selected[test]].argmax(1).numpy()
            for name,yp in predictions.items():
                allrows.append(dict(condicao=condition,semente=seed,modelo=name,n_treino=len(train),n_validacao=len(valid),n_teste=len(test),acuracia=accuracy_score(yy[test],yp),f1_macro=f1_score(yy[test],yp,labels=np.arange(nclass),average='macro',zero_division=0),epoca=bestepoch if name=='GCN' else None))
                rec=recall_score(yy[test],yp,labels=np.arange(nclass),average=None,zero_division=0)
                for label,val in zip(encoder.classes_,rec):allrec.append(dict(condicao=condition,semente=seed,modelo=name,classe=label,recall=float(val)))
                cms[f'{condition}_{seed}_{name}']=confusion_matrix(yy[test],yp,labels=np.arange(nclass)).tolist()
    frame=csv('gcn_baselines',pd.DataFrame(allrows));csv('recall_classes',pd.DataFrame(allrec));save('matrizes_confusao',{'classes':encoder.classes_.tolist(),'matrizes':cms})
    aggregate=frame.groupby(['condicao','modelo'])[['acuracia','f1_macro']].agg(['mean','std']);aggregate.columns=['_'.join(x) for x in aggregate.columns];csv('gcn_resumo',aggregate.reset_index())
    fig,ax=plt.subplots(figsize=(8,4));sub=aggregate.reset_index();sub=sub[sub.condicao.eq('com_separacao_temporal_rotulo')];ax.bar(sub.modelo,sub.f1_macro_mean,yerr=sub.f1_macro_std,color='gray',capsize=4);ax.set(ylabel='F1 macro (média ± DP de 3 sementes)',title='Rótulos de 2024–25; grafo de 2021–23');ax.tick_params(axis='x',labelrotation=12);fig.tight_layout();fig.savefig(FIG/'gcn.png');plt.close(fig)
    # Confusão agregada, mesma ordem de classes; não escolher semente pelo teste.
    mat=sum(np.array(cms[f'com_separacao_temporal_rotulo_{s}_GCN']) for s in [7,42,2026]);fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(mat,cmap='Greys');ax.set_xticks(range(nclass),encoder.classes_,rotation=75,ha='right');ax.set_yticks(range(nclass),encoder.classes_);ax.set(xlabel='Predito',ylabel='Verdade',title='GCN: confusão somada das três sementes');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(FIG/'confusao.png');plt.close(fig)
    result={'embedding':'16 autovetores não triviais do laplaciano normalizado; sem passeios/Word2Vec','embedding_nos':len(h),'embedding_comunidades':len(com),'embedding_comparacao':rows,'gcn_nos_elegiveis':len(eligible),'gcn_nos_grafo':len(gn),'rotulos_futuros_areas':dict(counts),'classes':encoder.classes_.tolist(),'classes_raras_regra':'áreas com menos de 20 autores elegíveis no rótulo futuro → Outras','empates_futuro_total':fties,'features':['log1p grau','log1p força','clustering','grau médio dos vizinhos'],'sementes':[7,42,2026],'treino':'grafo 2021–2023 em ambas as condições; splits idênticos estratificados por rótulo futuro','teste':'rótulo futuro 2024–2025 vs rótulo 2021–2025; teste somente após early stopping por validação','limite':'Transdutivo; arestas e features de todos os nós do passado visíveis, rótulos de teste não. Universo exige atividade futura: viés de sobrevivência. Não equivale a previsão prospectiva de afiliação ou mérito.'}
    save('05_aprendizado',result);return result,pd.DataFrame(rows),aggregate.reset_index()
