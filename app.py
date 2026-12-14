import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
import heapq, math, time, json
from collections import Counter

st.set_page_config(page_title="Advanced Shortest Path & Network Optimization Lab", page_icon="🛰️", layout="wide")
st.title("🛰️ Advanced Shortest Path & Network Optimization Lab")
st.caption("An integrated laboratory for logistics, transportation and resilient network decision-making")

CASES = {
"Regional supply chain":[
("Supplier A","Central Warehouse",8,42,55,18,10),("Supplier A","North Hub",13,60,72,25,12),
("Supplier B","Central Warehouse",6,30,40,14,8),("Supplier B","East Hub",9,48,50,19,10),
("Central Warehouse","North Hub",4,18,25,8,10),("Central Warehouse","South Hub",7,28,35,12,15),
("Central Warehouse","East Hub",5,22,27,9,8),("North Hub","Retail North",6,25,30,10,12),
("North Hub","East Hub",3,14,18,6,10),("East Hub","Retail East",4,16,20,7,10),
("East Hub","South Hub",2,9,12,4,15),("South Hub","Retail South",5,20,24,8,10),
("South Hub","Retail East",8,33,40,14,10),("Retail North","Retail East",7,31,38,13,10),
("Supplier B","South Hub",16,70,90,30,15)],
"Urban parcel network":[
("Depot","Zone A",4,5,12,2,10),("Depot","Zone B",7,7,16,3,10),("Depot","Zone C",9,8,20,4,12),
("Zone A","Zone D",5,4,10,2,10),("Zone A","Zone B",2,2,6,1,8),("Zone B","Zone D",3,3,7,1,10),
("Zone B","Zone E",6,5,13,2,12),("Zone C","Zone E",2,2,5,1,8),("Zone C","Zone F",8,7,18,3,10),
("Zone D","Zone G",4,3,8,1,10),("Zone E","Zone G",2,2,5,1,8),("Zone E","Zone F",3,3,7,1,10),
("Zone F","Customer F",4,4,9,2,10),("Zone G","Customer G",3,3,7,1,10),("Zone G","Customer F",6,5,12,2,12)],
"Emergency relief network":[
("Relief Base","Town A",5,20,25,8,15),("Relief Base","Town B",8,35,40,13,15),
("Town A","Town C",4,16,20,6,12),("Town A","Town B",2,9,12,3,10),("Town B","Town C",1,5,7,2,10),
("Town B","Town D",7,30,36,11,15),("Town C","Town D",3,12,15,5,10),("Town C","Town E",6,25,29,9,15),
("Town D","Town F",2,8,10,3,10),("Town E","Town F",2,9,11,3,10),("Town E","Town G",5,22,26,8,12),("Town F","Town G",1,4,6,2,8)],
"Negative-edge demonstration":[
("Origin","A",4,10,12,3,0),("Origin","B",5,12,15,4,0),("A","B",-3,4,5,1,0),
("A","Destination",8,18,20,6,0),("B","Destination",4,9,11,3,0)]
}
COLS=["From","To","Cost","Distance_km","Time_min","Emissions_kg","Uncertainty_pct"]
ATTR={"Cost":("Cost","cost units"),"Distance":("Distance_km","km"),"Travel time":("Time_min","minutes"),"Emissions":("Emissions_kg","kg CO₂e")}

def dijkstra(G,s,t=None):
    dist={n:math.inf for n in G}; prev={n:None for n in G}; dist[s]=0
    pq=[(0,s)]; done=set(); trace=[]; relax=0
    while pq:
        du,u=heapq.heappop(pq)
        if u in done: continue
        done.add(u); trace.append({"Event":"Finalize","Node":u,"Distance":du})
        if t is not None and u==t: break
        for v,x in G[u].items():
            nd=du+x["weight"]
            if nd<dist[v]:
                old=dist[v]; dist[v]=nd; prev[v]=u; relax+=1; heapq.heappush(pq,(nd,v))
                trace.append({"Event":"Relax","Node":v,"Distance":nd,"Detail":f"{u} → {v}: {old} → {nd:g}"})
    return dist,prev,trace,relax

def bellman_ford(G,s):
    d={n:math.inf for n in G}; p={n:None for n in G}; d[s]=0; edges=list(G.edges(data=True)); trace=[]
    for k in range(len(G)-1):
        changed=False
        for u,v,x in edges:
            if math.isfinite(d[u]) and d[u]+x["weight"]<d[v]:
                old=d[v]; d[v]=d[u]+x["weight"]; p[v]=u; changed=True
                trace.append({"Pass":k+1,"From":u,"To":v,"Old":old,"New":d[v]})
        if not changed: break
    neg=[(u,v) for u,v,x in edges if math.isfinite(d[u]) and d[u]+x["weight"]<d[v]]
    return d,p,trace,neg

def astar(G,s,t,h):
    g={n:math.inf for n in G}; p={n:None for n in G}; g[s]=0
    q=[(h.get(s,0),0,s)]; trace=[]; closed=set()
    while q:
        f,gu,u=heapq.heappop(q)
        if gu!=g[u]: continue
        closed.add(u); trace.append({"Event":"Expand","Node":u,"g":gu,"f":f})
        if u==t: break
        for v,x in G[u].items():
            ng=gu+x["weight"]
            if ng<g[v]:
                g[v]=ng;p[v]=u;heapq.heappush(q,(ng+h.get(v,0),ng,v))
                trace.append({"Event":"Improve","Node":v,"g":ng,"f":ng+h.get(v,0)})
    return g,p,trace,len(closed)

def path(prev,s,t):
    if s==t:return [s]
    if prev.get(t) is None:return []
    out=[];u=t
    while u is not None:
        out.append(u)
        if u==s:return out[::-1]
        u=prev.get(u)
    return []

def draw(G,p=None,s=None,t=None,title="Network"):
    pos=nx.spring_layout(G,seed=19)
    fig=go.Figure()
    for u,v,x in G.edges(data=True):
        x0,y0=pos[u];x1,y1=pos[v]
        fig.add_trace(go.Scatter(x=[x0,x1],y=[y0,y1],mode="lines",line=dict(color="#9AA4B2",width=1.5),
            hovertemplate=f"{u} → {v}<br>{x['weight']:g}<extra></extra>",showlegend=False))
        fig.add_annotation(x=(x0+x1)/2,y=(y0+y1)/2,text=f"{x['weight']:g}",showarrow=False,
                           font=dict(size=9),bgcolor="white")
    if p and len(p)>1:
        for u,v in zip(p[:-1],p[1:]):
            x0,y0=pos[u];x1,y1=pos[v]
            fig.add_trace(go.Scatter(x=[x0,x1],y=[y0,y1],mode="lines",line=dict(color="#16A34A",width=5),showlegend=False))
    colors=["#2563EB" if n==s else "#DC2626" if n==t else "#16A34A" if p and n in p else "#F59E0B" for n in G]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G],y=[pos[n][1] for n in G],mode="markers+text",
        text=list(G),textposition="top center",marker=dict(size=23,color=colors,line=dict(color="white",width=1.5)),
        hovertemplate="%{text}<extra></extra>",showlegend=False))
    fig.update_layout(title=title,height=500,margin=dict(l=5,r=5,t=45,b=5),xaxis_visible=False,yaxis_visible=False,plot_bgcolor="white")
    return fig

st.sidebar.header("Network configuration")
case=st.sidebar.selectbox("Case study",list(CASES))
if st.session_state.get("case")!=case:
    st.session_state.edges=pd.DataFrame(CASES[case],columns=COLS);st.session_state.case=case
directed=st.sidebar.toggle("Directed network",True)
objective=st.sidebar.selectbox("Optimization objective",list(ATTR))
st.sidebar.caption("Edit edge attributes. Dijkstra and A* require non-negative selected weights.")
df=st.sidebar.data_editor(st.session_state.edges,num_rows="dynamic",use_container_width=True,
    column_config={"Uncertainty_pct":st.column_config.NumberColumn(min_value=0,max_value=100)})
st.session_state.edges=df
if st.sidebar.button("Reset case study"):
    st.session_state.edges=pd.DataFrame(CASES[case],columns=COLS);st.rerun()
if df.empty: st.error("Add at least one edge.");st.stop()
if df[["From","To"]].isna().any().any():st.error("From and To cannot be blank.");st.stop()
for c in COLS[2:]:df[c]=pd.to_numeric(df[c],errors="coerce")
if df[COLS[2:]].isna().any().any():st.error("All edge attributes must be numeric.");st.stop()
if (df[["Distance_km","Time_min","Emissions_kg","Uncertainty_pct"]]<0).any().any():
    st.error("Distance, time, emissions and uncertainty must be non-negative.");st.stop()
if (df.Uncertainty_pct>100).any():st.error("Uncertainty must not exceed 100%.");st.stop()
if df.duplicated(["From","To"]).any():st.warning("Duplicate links: the last row for a repeated From–To pair is used.")
G=nx.DiGraph() if directed else nx.Graph()
weight_col,unit=ATTR[objective]
for r in df.itertuples(index=False):
    G.add_edge(str(r[0]),str(r[1]),weight=float(getattr(r,weight_col)),
        Cost=float(r[2]),Distance_km=float(r[3]),Time_min=float(r[4]),Emissions_kg=float(r[5]),Uncertainty_pct=float(r[6]))
nodes=sorted(G.nodes);negative=any(x["weight"]<0 for _,_,x in G.edges(data=True))
if not nodes:st.stop()

st.header("1. Network overview")
m=st.columns(4)
m[0].metric("Locations",len(G));m[1].metric("Links",G.number_of_edges())
m[2].metric("Network","Directed" if directed else "Undirected");m[3].metric("Negative selected weights","Yes" if negative else "No")
st.caption(f"Current objective: **{objective}** ({unit}).")
st.plotly_chart(draw(G,title="Configured weighted network"),use_container_width=True)

st.header("2. Shortest-path algorithm laboratory")
c1,c2,c3=st.columns(3)
source=c1.selectbox("Source",nodes,index=0);target=c2.selectbox("Destination",nodes,index=min(1,len(nodes)-1))
algo=c3.selectbox("Algorithm",["Dijkstra","Bellman–Ford","A* Search"])
with st.expander("A* heuristic values"):
    st.markdown("Enter h(node), an estimate of remaining cost to the selected target. For guaranteed optimality it must be admissible (never overestimate). All zeros are safe.")
    hdf=st.data_editor(pd.DataFrame({"Node":nodes,"Heuristic":[0.0]*len(nodes)}),hide_index=True,use_container_width=True,key="hdf")
h={str(r.Node):float(r.Heuristic) for r in hdf.itertuples(index=False)}
res=None
if algo=="Dijkstra":
    if negative:st.error("Dijkstra is disabled: selected edge weights include a negative value.")
    else:
        t0=time.perf_counter();res=dijkstra(G,source,target);elapsed=time.perf_counter()-t0
elif algo=="A* Search":
    if negative:st.error("A* is disabled: selected edge weights include a negative value.")
    else:
        t0=time.perf_counter();ad,ap,at,expanded=astar(G,source,target,h);elapsed=time.perf_counter()-t0
        res=(ad,ap,at,expanded)
else:
    t0=time.perf_counter();bd,bp,bt,neg=bellman_ford(G,source);elapsed=time.perf_counter()-t0
    if neg:st.error(f"Reachable negative cycle detected: {neg}")
    else:res=(bd,bp,bt,len(bt))
if res:
    d,p,tr,ops=res;route=path(p,source,target);ok=bool(route) and math.isfinite(d[target])
    if ok:st.success(f"Minimum {objective.lower()}: **{d[target]:.4g} {unit}**")
    else:st.warning("Destination is unreachable.")
    st.markdown("**Route:** "+" → ".join(route) if ok else "**Route:** unavailable")
    left,right=st.columns([1.2,1])
    with left:st.plotly_chart(draw(G,route if ok else None,source,target,f"{algo} route"),use_container_width=True)
    with right:
        st.metric("Total objective",f"{d[target]:.4g} {unit}" if ok else "Unreachable")
        st.metric("Links",len(route)-1 if ok else "—");st.metric("Runtime",f"{elapsed*1000:.3f} ms")
        if ok:
            legs=[]
            for i,(u,v) in enumerate(zip(route[:-1],route[1:]),1):
                x=G[u][v];legs.append({"Leg":i,"From":u,"To":v,"Selected weight":x["weight"],
                    "Cost":x["Cost"],"Distance km":x["Distance_km"],"Time min":x["Time_min"],"Emissions kg":x["Emissions_kg"]})
            st.dataframe(pd.DataFrame(legs),hide_index=True,use_container_width=True)
    st.subheader("Algorithm execution trace")
    st.dataframe(pd.DataFrame(tr),hide_index=True,use_container_width=True)
    st.download_button("Download trace CSV",pd.DataFrame(tr).to_csv(index=False).encode(),"algorithm_trace.csv","text/csv")

st.header("3. Algorithm comparison and benchmarking")
bench=[]
if not negative:
    for name,fn in [("Dijkstra",lambda:dijkstra(G,source,target)),("A* (zero heuristic)",lambda:astar(G,source,target,{n:0 for n in nodes}))]:
        t0=time.perf_counter();o=fn();elapsed=time.perf_counter()-t0
        dd,pp=o[0],o[1];rr=path(pp,source,target)
        bench.append({"Algorithm":name,"Path weight":dd[target] if math.isfinite(dd[target]) else np.nan,
                      "Path":" → ".join(rr) if rr else "Unreachable","Runtime ms":elapsed*1000})
bf=bellman_ford(G,source)
if not bf[3]:
    t0=time.perf_counter();bf=bellman_ford(G,source);elapsed=time.perf_counter()-t0
    rr=path(bf[1],source,target)
    bench.append({"Algorithm":"Bellman–Ford","Path weight":bf[0][target] if math.isfinite(bf[0][target]) else np.nan,
                  "Path":" → ".join(rr) if rr else "Unreachable","Runtime ms":elapsed*1000})
else:st.info("Bellman–Ford detects a reachable negative cycle; finite path comparison is not meaningful.")
if bench:
    bdf=pd.DataFrame(bench);st.dataframe(bdf,hide_index=True,use_container_width=True)
    st.plotly_chart(px.bar(bdf,x="Algorithm",y="Runtime ms",title="Observed single-run execution time"),use_container_width=True)
st.caption("Small-graph micro-benchmarks are noisy. Use repeated runs and larger graph families for defensible performance conclusions.")

st.header("4. Dynamic network and disruption simulation")
edge_labels=[f"{u} → {v} (weight {x['weight']:g})" for u,v,x in G.edges(data=True)]
if edge_labels:
    selected=st.selectbox("Link to modify",edge_labels);idx=edge_labels.index(selected)
    eu,ev,_=list(G.edges(data=True))[idx]
    mode=st.radio("Scenario",["Close link","Increase link weight"],horizontal=True)
    factor=st.slider("Congestion multiplier",1.0,5.0,2.0,.25) if mode=="Increase link weight" else 1.0
    H=G.copy()
    if mode=="Close link":H.remove_edge(eu,ev)
    else:H[eu][ev]["weight"]*=factor
    if negative:st.info("Dynamic Dijkstra analysis requires non-negative selected weights.")
    else:
        base=dijkstra(G,source,target)[0][target];new=dijkstra(H,source,target)[0][target]
        a,b=st.columns(2);a.metric("Baseline",f"{base:.4g}" if math.isfinite(base) else "Unreachable")
        b.metric("Scenario",f"{new:.4g}" if math.isfinite(new) else "Unreachable",
                 delta=new-base if math.isfinite(new) and math.isfinite(base) else None,delta_color="inverse")
        npth=path(dijkstra(H,source,target)[1],source,target)
        st.plotly_chart(draw(H,npth if npth else None,source,target,"Network after disruption / congestion"),use_container_width=True)

st.header("5. Multi-objective routing")
st.markdown("Weighted-sum scalarization combines normalized cost, distance, time and emissions. Importance weights express the decision-maker's preferences.")
v=st.columns(4)
wc=v[0].slider("Cost importance",0,100,40);wd=v[1].slider("Distance importance",0,100,20)
wt=v[2].slider("Time importance",0,100,30);we=v[3].slider("Emissions importance",0,100,10)
weights=np.array([wc,wd,wt,we],float)
if weights.sum()==0:weights[0]=1
weights/=weights.sum();attrs=["Cost","Distance_km","Time_min","Emissions_kg"]
vals=np.array([[x[a] for a in attrs] for _,_,x in G.edges(data=True)],float)
lo=vals.min(axis=0);span=vals.max(axis=0)-lo;span[span==0]=1
M=G.copy()
for u,vv,x in M.edges(data=True):
    x["weight"]=float(np.dot(weights,(np.array([x[a] for a in attrs])-lo)/span))
md,mp,_,_=dijkstra(M,source,target);mr=path(mp,source,target)
if mr:
    totals={a:sum(G[u][v][a] for u,v in zip(mr[:-1],mr[1:])) for a in attrs}
    st.success("Preferred weighted-sum route: "+" → ".join(mr))
    z=st.columns(4)
    z[0].metric("Cost",f"{totals['Cost']:.2f}");z[1].metric("Distance",f"{totals['Distance_km']:.2f} km")
    z[2].metric("Time",f"{totals['Time_min']:.2f} min");z[3].metric("Emissions",f"{totals['Emissions_kg']:.2f} kg")
    st.plotly_chart(draw(G,mr,source,target,"Multi-objective preferred route"),use_container_width=True)
st.caption("This is weighted-sum scalarization, not a full Pareto-frontier algorithm. Results depend on normalization and selected preferences.")

st.header("6. Stochastic shortest-path analysis")
st.markdown("Monte Carlo independently perturbs each edge using a normal distribution; standard deviation is uncertainty_pct × base weight. Negative draws are clipped to zero.")
samples=st.slider("Monte Carlo replications",100,3000,500,100);seed=st.number_input("Random seed",0,999999,42)
if negative:st.info("Monte Carlo Dijkstra simulation requires non-negative base weights.")
elif st.button("Run Monte Carlo simulation",type="primary"):
    rng=np.random.default_rng(int(seed));outcomes=[];routes=[]
    prog=st.progress(0)
    edges=list(G.edges(data=True))
    for i in range(samples):
        H=G.copy()
        for u,vv,x in edges:
            sd=abs(x["weight"])*x["Uncertainty_pct"]/100
            H[u][vv]["weight"]=max(0,float(rng.normal(x["weight"],sd)))
        dd,pp,_,_=dijkstra(H,source,target);rr=path(pp,source,target)
        outcomes.append(dd[target] if rr else np.nan);routes.append(" → ".join(rr) if rr else "Unreachable")
        if (i+1)%max(1,samples//50)==0:prog.progress((i+1)/samples)
    good=np.array([x for x in outcomes if math.isfinite(x)])
    if len(good):
        st.session_state.mc={"values":good.tolist(),"routes":routes,"samples":samples}
if "mc" in st.session_state:
    mc=st.session_state.mc;arr=np.array(mc["values"]);z=st.columns(4)
    z[0].metric("Successful samples",f"{len(arr)}/{mc['samples']}");z[1].metric("Mean",f"{arr.mean():.3f}")
    z[2].metric("95th percentile",f"{np.percentile(arr,95):.3f}");z[3].metric("Std. deviation",f"{arr.std():.3f}")
    st.plotly_chart(px.histogram(pd.DataFrame({"Shortest path weight":arr}),x="Shortest path weight",nbins=35,title="Monte Carlo shortest-path distribution"),use_container_width=True)
    freq=pd.Series(mc["routes"]).value_counts().rename_axis("Route").reset_index(name="Frequency")
    freq["Share %"]=100*freq.Frequency/mc["samples"];st.dataframe(freq,hide_index=True,use_container_width=True)
    st.download_button("Download Monte Carlo values",pd.DataFrame({"Shortest path weight":arr}).to_csv(index=False).encode(),"monte_carlo_results.csv","text/csv")

st.header("7. Network structure and resilience analytics")
deg=pd.DataFrame({"Node":nodes,"In-degree":[G.in_degree(n) if directed else G.degree(n) for n in nodes],
                  "Out-degree":[G.out_degree(n) if directed else G.degree(n) for n in nodes]})
bc=nx.betweenness_centrality(G,weight="weight");deg["Betweenness"]=[bc[n] for n in nodes]
a,b,c=st.columns(3);a.metric("Density",f"{nx.density(G):.3f}")
a.metric("Components",nx.number_weakly_connected_components(G) if directed else nx.number_connected_components(G))
b.metric("Average degree",f"{np.mean([G.degree(n) for n in nodes]):.2f}");c.metric("Mean betweenness",f"{np.mean(list(bc.values())):.3f}")
st.dataframe(deg,hide_index=True,use_container_width=True)
st.plotly_chart(px.bar(deg,x="Node",y=["In-degree","Out-degree"],barmode="group",title="Node connectivity"),use_container_width=True)
st.plotly_chart(px.bar(deg,x="Node",y="Betweenness",title="Weighted betweenness centrality"),use_container_width=True)

st.header("8. Export and algorithm guide")
payload={"case":case,"directed":directed,"objective":objective,"edges":df.to_dict(orient="records")}
st.download_button("Download network JSON",json.dumps(payload,indent=2,default=str),"network.json","application/json")
with st.expander("Theory, assumptions and complexity"):
    st.markdown("""
**Dijkstra:** Requires non-negative edge weights. Binary-heap complexity: O((V+E) log V).

**Bellman–Ford:** Handles negative edges and detects negative cycles reachable from the source. Complexity: O(VE).

**A\*:** Uses f(n)=g(n)+h(n). Optimality requires an admissible heuristic; an all-zero heuristic is safe and yields Dijkstra-like ordering.

**Multi-objective routing:** Weighted-sum scalarization normalizes attributes and combines them using user preferences. It does not enumerate the complete Pareto frontier.

**Monte Carlo:** Independent normal perturbations are sampled using edge uncertainty percentages; negative samples are clipped to zero. These assumptions should be calibrated for real applications.
""")
st.caption("Research and teaching prototype. Validate network data, heuristic admissibility and stochastic assumptions before operational use.")
