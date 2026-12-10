"""Test-split summary of the repeated main runs: python scripts/analyze_final.py experiments/a100_final_20261210"""
import csv, json, glob, statistics as st, collections as C, os
M=["A","B","C","Coarse","D","D-nosplit","D-noperbox"]
import sys
os.chdir(sys.argv[1] if len(sys.argv)>1 else ".")
reps=sorted(glob.glob("main_rep*/turns.csv"))
# per rep, test split totals per method
tot=C.defaultdict(list); ident=C.defaultdict(list); stale=C.defaultdict(list)
kind=C.defaultdict(lambda:C.defaultdict(list)); nk=C.Counter(); peak=C.defaultdict(list)
detc=C.defaultdict(list)
for f in reps:
    rows=[r for r in csv.DictReader(open(f)) if r["split"]=="test"]
    for m in M:
        rr=[r for r in rows if r["method"]==m]
        tot[m].append(sum(float(r["turn_total_ms"]) for r in rr)/1000)
        ident[m].append(100*sum(1 for r in rr if r["agree_same_count"]=="1" and float(r["agree_min_iou"])>=0.999 and float(r["agree_label_match"])>=0.999)/len(rr))
        stale[m].append(100*sum(int(r["stale"]) for r in rr)/len(rr))
        peak[m].append(max(float(r["peak_gpu_mem_mb"]) for r in rr))
        detc[m].append(sum(int(r["detect_calls"]) for r in rr))
        g=C.defaultdict(list)
        for r in rr: g[r["kind"]].append(float(r["turn_total_ms"]))
        for k,v in g.items(): kind[m][k].append(st.mean(v))
        if m=="A" and f==reps[0]:
            for r in rr: nk[r["kind"]]+=1
    print(f, "test turns per method:", len(rr))
print("turn kinds (test):", dict(nk), "total", sum(nk.values()))
A=st.mean(tot["A"])
print("\nmethod   total_s(mean±sd)  speedup  identical%  stale%  detect_calls  peakMB")
for m in M:
    t=tot[m]; print(f"{m:11s} {st.mean(t):6.2f}±{st.stdev(t):.2f}   {A/st.mean(t):.2f}x   {st.mean(ident[m]):6.1f}   {st.mean(stale[m]):5.1f}   {st.mean(detc[m]):5.0f}   {max(peak[m]):.0f}")
print("\nper-kind mean ms (avg of reps)")
ks=sorted(nk)
print("kind".ljust(14)+"".join(m.rjust(11) for m in M))
for k in ks: print(k.ljust(14)+"".join(f"{st.mean(kind[m][k]):11.1f}" for m in M))
# threshold-share sensitivity: D vs Coarse/C savings attributable to threshold
thr=nk["threshold"]; n=sum(nk.values())
print(f"\nthreshold share {thr}/{n}={thr/n:.1%}")
sv=st.mean(kind["C"]["threshold"])-st.mean(kind["D"]["threshold"])
print("per threshold turn saving D vs C ms:", round(sv,1))
