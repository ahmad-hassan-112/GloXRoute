#!/usr/bin/env python3
"""Independent, additive reviewer checks for GloXRoute v4. See docs/step2_validation.md."""
import argparse
import copy
import json
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import core.config as cfg
import core.utils as cu
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.coordinator import GlobalCoordinator
from core.events import SnapshotCoordinator, BurstyDynamics
from core.routers import HybridXAIRouter, ShortestPathRouter
from core.reference_routers import EffectiveCostOracleRouter
from core.metrics import realised_latency, set_jitter_seed, _uniform
from experiments import extra as rx
from experiments import accountability as ac


def setup(seed, kappa, condition='normal'):
    rx.set_condition(condition)
    cfg.CONGESTION_LAMBDA = cu.CONGESTION_LAMBDA = kappa
    random.seed(seed); np.random.seed(seed); set_jitter_seed(seed)
    G, agents = build_ioa_network(seed=seed, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
    tasks = generate_tasks(seed=seed, num_agents=cfg.NUM_AGENTS, mode='exhaustive')
    return G, agents, tasks


def eligible(agents, task):
    # Match paper's exclusion of source-capability pairs, including failed sources.
    return task.required_capability not in agents[task.source].capabilities


def outcome(G, agents, task, path):
    ok = bool(path and path[0] == task.source and
              all(not agents[n].failed for n in path) and
              task.required_capability in agents[path[-1]].capabilities)
    delay = realised_latency(G, agents, task, path) if ok else math.inf
    return bool(ok and math.isfinite(delay)), delay


def paired_summary(df, groups, ref, metrics, out):
    # Each seed is the independent unit. Bootstrap paired mean differences.
    rng = np.random.default_rng(73219)
    rows = []
    for key, g in df.groupby(groups):
        if not isinstance(key, tuple): key = (key,)
        baseline = g[g.method == ref].set_index('seed')
        for method, m in g.groupby('method'):
            x = m.set_index('seed')
            for metric in metrics:
                d = (x[metric] - baseline[metric]).dropna().to_numpy()
                if not len(d): continue
                ci = np.quantile(rng.choice(d, (10000, len(d)), replace=True).mean(1), [.025,.975]) if len(d)>1 else [np.nan,np.nan]
                rows.append(dict(zip(groups,key), method=method, reference=ref, metric=metric,
                                 n_seeds=len(d), mean_difference=d.mean(), ci_low=ci[0], ci_high=ci[1]))
    pd.DataFrame(rows).to_csv(out,index=False)


def route_claims(G, claimed, tasks, cost_only):
    # Independent routes, identical raw selected-hop logging in both arms.
    coord = GlobalCoordinator(G, claimed); coord.update_guidance()
    router = HybridXAIRouter(coord, cost_only=cost_only, record_trace=True)
    w = cu.effective_edge_weight(claimed)
    hops, delivered = [], 0
    for k, task in enumerate(tasks):
        if k and k % cfg.COORDINATOR_UPDATE_INTERVAL == 0: coord.update_guidance()
        router.trace = []
        path = router.route(G,claimed,task).path
        delivered += int(outcome(G,claimed,task,path)[0])
        for i,(u,v) in enumerate(zip(path[:-1],path[1:])):
            a,b = claimed[u],claimed[v]
            c = w(u,v,G[u][v])
            if c is None: raise RuntimeError('Nontraversable hop in accountability run')
            hops.append(dict(k=k,task=task.task_id,hop=i,u=u,v=v,ell=G[u][v]['latency'],
                pred_cost=c,cl_lu=a.load,cl_lv=b.load,cl_match=float(a.protocol==b.protocol),cl_rel=b.reliability))
    return pd.DataFrame(hops), delivered / len(tasks)


def observe_paired(H,true,seed,trial):
    # Same retry variate for the same task/hop/link, independent of router ordering.
    O = H.copy(); kap=cfg.CONGESTION_LAMBDA
    trans=np.array([true[u].protocol!=true[v].protocol for u,v in zip(H.u,H.v)])
    cost=H.ell.to_numpy()+cfg.PROTOCOL_PENALTY*trans+kap*np.maximum([true[u].load for u in H.u],[true[v].load for v in H.v])
    retry=np.array([_uniform(8819,seed,trial,t,h,u,v)>true[v].reliability for t,h,u,v in zip(H.task,H.hop,H.u,H.v)])
    jit=np.array([ac.jitter_factor(t,h,u,v) for t,h,u,v in zip(H.task,H.hop,H.u,H.v)])
    O['obs_trans']=trans.astype(float); O['obs_retry']=retry.astype(float); O['obs_delay']=cost*jit+ac.RETRY_MS*retry
    return O


def audit_seed(seed,kap,n_liars,n_controls):
    G,base,tasks=setup(seed,kap)
    tasks=[t for t in tasks if eligible(base,t)]
    H0, _=route_claims(G,base,tasks,False)
    traffic=pd.concat([H0.u,H0.v]).value_counts().to_dict()
    rng=np.random.default_rng(90000+seed)
    rows=[]
    for ti,attr in enumerate(['none']*n_controls + [a for a in ac.ATTRS for _ in range(n_liars)]):
        true,claimed,liar=(base,base,None) if attr=='none' else ac.make_liar(base,G,attr,traffic,rng)
        set_jitter_seed(seed*1000+ti)
        for method,cost_only in [('GloXRoute',False),('CoordinatorOnly',True)]:
            H,success=route_claims(G,claimed,tasks,cost_only)
            O=observe_paired(H,true,seed,ti)
            for kind in ['full','cost_only','path_only']:
                stat,agent,guess=ac.top(ac.audit(O,kind))
                rows.append(dict(method=method,kappa=kap,seed=seed,trial=ti,liar_attr=attr,liar=liar,tasks=len(tasks),auditor=kind,stat=stat,accused=agent,accused_attr=guess,success_rate=success,liar_hops=int(((O.u==liar)|(O.v==liar)).sum()) if liar is not None else 0,mean_task_delay=O.groupby('k').obs_delay.sum().mean()))
    return pd.DataFrame(rows)


def audit_run(a,out):
    parts=[]
    for kap in a.kappa:
        for seed in a.seeds:
            parts.append(audit_seed(seed,kap,a.liars,a.controls))
            pd.concat(parts).to_csv(out/'audit_raw.csv',index=False)
            print('audit',kap,seed,'done',flush=True)
    raw=pd.concat(parts,ignore_index=True)
    # Same leave-one-seed-out false-alarm calibration, separately per routing arm.
    scored=pd.concat([ac.score(g) for _,g in raw.groupby('method')],ignore_index=True)
    scored.to_csv(out/'audit_trials.csv',index=False)
    pd.concat([ac.summary(g).assign(method=m) for m,g in scored.groupby('method')]).to_csv(out/'audit_summary.csv',index=False)
    liars=scored[(scored.liar_attr!='none') & (scored.auditor=='full')]
    p=liars.groupby(['kappa','seed','method']).agg(joint_identification=('attr_ok','mean'),wrong_agent=('false_accusation','mean')).reset_index()
    p.to_csv(out/'audit_full_seed.csv',index=False)
    paired_summary(p,['kappa'],'CoordinatorOnly',['joint_identification','wrong_agent'],out/'audit_paired.csv')


def deadline_seed(seed,kap,condition,slas):
    G,agents,tasks=setup(seed,kap,condition)
    # Fixed user-supplied absolute routing SLAs; no oracle or graph used to generate them.
    # Route once for each SLA because the absolute deadline may alter decisions.
    rows=[]
    for sla in slas:
        for method in ['GloXRoute','CoordinatorOnly','Oracle','ShortestPath']:
            coord=GlobalCoordinator(G,agents); coord.update_guidance()
            router=(HybridXAIRouter(coord,cost_only=method=='CoordinatorOnly',record_trace=True) if method in ['GloXRoute','CoordinatorOnly'] else EffectiveCostOracleRouter() if method=='Oracle' else ShortestPathRouter())
            records=[]
            for k,task in enumerate(tasks):
                if k and k%cfg.COORDINATOR_UPDATE_INTERVAL==0: coord.update_guidance()
                if not eligible(agents,task): continue
                t=copy.copy(task)
                if isinstance(router,HybridXAIRouter):
                    # Existing API expects a factor times cached d0. Convert without oracle access.
                    d0=coord.distance[t.source][t.required_capability]
                    t.deadline=sla/d0 if math.isfinite(d0) and d0>0 else 1.0
                    router.trace=[]
                path=router.route(G,agents,t).path
                ok,delay=outcome(G,agents,t,path)
                records.append((ok,not ok or delay>sla,delay if ok else np.nan))
            x=np.array(records,dtype=float)
            rows.append(dict(seed=seed,kappa=kap,condition=condition,sla_ms=sla,method=method,n_tasks=len(x),success_rate=x[:,0].mean(),deadline_miss_rate=x[:,1].mean(),mean_realised_ms=np.nanmean(x[:,2])))
    return pd.DataFrame(rows)


def deadline_run(a,out):
    parts=[]
    for kap in a.kappa:
        for condition in a.conditions:
            for seed in a.seeds:
                parts.append(deadline_seed(seed,kap,condition,a.slas))
                pd.concat(parts).to_csv(out/'deadline_seed.csv',index=False)
                print('deadline',kap,condition,seed,'done',flush=True)
    df=pd.concat(parts); groups=['kappa','condition','sla_ms']
    df.groupby(groups+['method']).mean(numeric_only=True).drop(columns='seed').to_csv(out/'deadline_summary.csv')
    paired_summary(df,groups,'Oracle',['deadline_miss_rate','success_rate'],out/'deadline_paired.csv')


def encoded(obj):
    return len(json.dumps(obj,separators=(',',':'),allow_nan=False).encode('utf-8'))


def report(n,a):
    return dict(type='state',agent=int(n),load=float(a.load),failed=bool(a.failed))


class ByteCoordinator(SnapshotCoordinator):
    def start(self):
        self.collection_bytes=self.guidance_bytes=0
        self.wire_count=0
        super().start()
        # Existing experiment excludes initial state acquisition. Report separately.
        self.bootstrap_bytes=sum(encoded(dict(type='initial_state',agent=int(n),load=float(a.load),failed=bool(a.failed),protocol=a.protocol,capabilities=sorted(a.capabilities))) for n,a in self.agents.items())

    def observe(self):
        before={n:(v.load,v.failed) for n,v in self.view.items()}
        old=self.collection_msgs
        changed=super().observe()
        if self.mode=='fixed':
            ids=[n for n,v in self.view.items() if not v.failed] if changed else []
        else:
            ids=[n for n,v in self.view.items() if before[n]!=(v.load,v.failed)]
        assert len(ids)==self.collection_msgs-old, 'Collection counter mismatch'
        self.collection_bytes+=sum(encoded(report(n,self.view[n])) for n in ids)
        self.wire_count+=len(ids)
        return changed

    def _run_dijkstra(self,capability):
        old=self.lifetime_dijkstra_runs
        dist,paths=super()._run_dijkstra(capability)
        if self.lifetime_dijkstra_runs>old:
            for n in self.G.nodes():
                d=dist.get(n); p=paths.get(n,[])
                self.guidance_bytes+=encoded(dict(type='guidance',agent=int(n),capability=capability,version=self.state_version,distance=float(d) if d is not None else None,hint=1/(1+float(d)) if d is not None else 0.0,next_hop=int(p[-2]) if len(p)>1 else int(n) if p else None))
                self.wire_count+=1
        return dist,paths


def byte_seed(seed,kap):
    G,agents,tasks=setup(seed,kap)
    dyn=BurstyDynamics(G,agents,seed=seed)
    rows=[]
    policies=[('fixed-10',dict(mode='fixed',interval=10)),('fixed-50',dict(mode='fixed',interval=50)),('fixed-100',dict(mode='fixed',interval=100)),('adaptive-0.4-4.0',dict(mode='adaptive',delta=.4,theta=4.0)),('oracle',None)]
    for method,kw in policies:
        dyn.reset(); oracle=kw is None
        initial_bytes=sum(encoded(dict(type='initial_state',agent=int(i),load=float(v.load),failed=bool(v.failed),protocol=v.protocol,capabilities=sorted(v.capabilities))) for i,v in agents.items())
        coord=None if oracle else ByteCoordinator(G,agents,**kw)
        if coord: coord.start()
        router=EffectiveCostOracleRouter() if oracle else HybridXAIRouter(coord,router_name='GloXRoute')
        n=miss=collection=0
        for t in tasks:
            if coord: coord.observe()
            if oracle and not cu.source_can_solve(agents,t) and not agents[t.source].failed:
                collection+=sum(encoded(report(i,v)) for i,v in agents.items() if not v.failed)
            path=router.route(G,agents,t).path
            if eligible(agents,t):
                n+=1; ok,delay=outcome(G,agents,t,path)
                # Original relative deadline for the byte experiment, to match the dynamic benchmark.
                optimum=cu.shortest_capability_latency(G,agents,t)
                miss+=int(not ok or delay>t.deadline*optimum)
            dyn.step()
        if coord:
            assert coord.wire_count==coord.messages(), 'Message count mismatch'
            msgs=coord.messages(); collection=coord.collection_bytes; guide=coord.guidance_bytes; boot=coord.bootstrap_bytes
        else:
            msgs=router.control_messages_total; guide=0; boot=initial_bytes
        rows.append(dict(seed=seed,kappa=kap,method=method,n_tasks=n,control_messages=msgs,collection_bytes=collection,guidance_bytes=guide,total_payload_bytes=collection+guide,bootstrap_bytes_separate=boot,messages_per_routed_task=msgs/n,payload_bytes_per_routed_task=(collection+guide)/n,deadline_miss_rate=miss/n))
    return pd.DataFrame(rows)


def byte_run(a,out):
    parts=[]
    for kap in a.kappa:
        for seed in a.seeds:
            parts.append(byte_seed(seed,kap)); pd.concat(parts).to_csv(out/'bytes_seed.csv',index=False)
            print('bytes',kap,seed,'done',flush=True)
    df=pd.concat(parts)
    df.groupby(['kappa','method']).mean(numeric_only=True).drop(columns='seed').to_csv(out/'bytes_summary.csv')
    paired_summary(df,['kappa'],'oracle',['payload_bytes_per_routed_task','messages_per_routed_task','deadline_miss_rate'],out/'bytes_paired.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=['audit','deadline','bytes','all'])
    p.add_argument('--seeds',nargs='+',type=int,default=list(cfg.SEEDS))
    p.add_argument('--kappa',nargs='+',type=float,default=[1.,5.])
    p.add_argument('--conditions',nargs='+',default=['normal','congestion','failure'],choices=['normal','congestion','failure'])
    p.add_argument('--slas',nargs='+',type=float,default=[5.,10.,20.,40.])
    p.add_argument('--liars',type=int,default=5); p.add_argument('--controls',type=int,default=5)
    p.add_argument('--out-dir',default='outputs/step2_validation')
    a=p.parse_args(); out=Path(a.out_dir)
    if len(set(a.seeds))!=len(a.seeds): p.error('Seeds must be unique')
    if a.experiment in ['audit','all'] and len(a.seeds)<2: p.error('Audit requires >=2 seeds for held-out controls')
    if min(a.slas)<=0 or min(a.kappa)<0 or min(a.liars,a.controls)<1: p.error('Invalid parameters')
    if out.exists() and any(out.iterdir()): p.error('Output directory not empty; choose a fresh one')
    out.mkdir(parents=True,exist_ok=True); (out/'settings.json').write_text(json.dumps(vars(a),indent=2))
    if a.experiment in ['audit','all']: audit_run(a,out)
    if a.experiment in ['deadline','all']: deadline_run(a,out)
    if a.experiment in ['bytes','all']: byte_run(a,out)

if __name__=='__main__': main()
