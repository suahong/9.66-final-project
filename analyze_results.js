// Node.js >=18; run node analyze_results.js from the repository root.
const fs=require("node:fs"),path=require("node:path");
const inputs=["results/human_responses.csv","results/bayes_basic.csv","results/bayes_pairs.csv","results/Qwen__Qwen2.5-0.5B-Instruct_permuted.csv","results/Qwen__Qwen2.5-3B-Instruct_permuted.csv","results/Qwen__Qwen2.5-7B-Instruct_permuted.csv","context_bags.csv"];
function calculate(inputs){
  function parse(s){
    let rows=[],r=[],v="",q=false;
    for(let i=0;i<s.length;i++){
      const c=s[i];
      if(q){if(c==='"'){if(s[i+1]==='"'){v+='"';i++;}else q=false;}else v+=c;}
      else if(c==='"')q=true;
      else if(c===","){r.push(v);v="";}
      else if(c==="\n"){r.push(v);rows.push(r);r=[];v="";}
      else if(c!=="\r"&&c!=="\uFEFF")v+=c;
    }
    if(v||r.length){r.push(v);rows.push(r);}
    if(q)throw Error("Malformed CSV");
    const h=rows.shift();return rows.filter(r=>r.some(Boolean)).map(r=>{if(r.length!==h.length)throw Error("CSV width mismatch");return Object.fromEntries(h.map((k,i)=>[k,r[i]]));});
  }
  const check=(b,s)=>{if(!b)throw Error(s);};
  const names=["Human","Bayes basic","Bayes pairs","Qwen 0.5B","Qwen 3B","Qwen 7B"];
  const conditions=[["associated","AB"],["associated","AC"],["neutral","AB"],["associated","mixed"],["neutral","mixed"],["associated","homogeneous"],["neutral","homogeneous"]];
  const key=(s,p,n)=>n===0?`${s}_baseline_0`:`${s}_${p}_${n}`;
  const expected=["associated_baseline_0","neutral_baseline_0",...conditions.flatMap(([s,p])=>Array.from({length:6},(_,i)=>key(s,p,i+1)))];
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,avg=a=>[0,1,2].map(i=>mean(a.map(x=>x[i]))),norm=a=>a.map(x=>x/a.reduce((s,v)=>s+v,0));
  const p=r=>{const a=["p_A","p_B","p_C"].map(k=>r[k]===""?NaN:Number(r[k]));check(a.every(x=>Number.isFinite(x)&&x>=0&&x<=1)&&Math.abs(a.reduce((s,x)=>s+x,0)-1)<1e-5,"Invalid probability "+r.trial_id);return norm(a);};
  const parsed=inputs.slice(0,6).map(parse),meta=new Map();
  const groups=parsed.map((rows,i)=>{check(rows.length===[180,44,44,264,264,264][i],"Wrong row count "+names[i]);const m=new Map();for(const r of rows){check(expected.includes(r.trial_id),"Unexpected trial");const sig=[r.semantic_condition,r.pattern,r.n_bags,r.human_core,r.object_A,r.object_B,r.object_C].join("|");if(meta.has(r.trial_id))check(meta.get(r.trial_id)===sig,"Metadata mismatch");else meta.set(r.trial_id,sig);const a=m.get(r.trial_id)||[];a.push(r);m.set(r.trial_id,a);}return m;});
  const matched=expected.filter(k=>groups[0].has(k));check(matched.length===12,"Wrong matched trials");
  const ids=[...new Set(parsed[0].map(r=>r.participant_id))].sort();check(ids.length===15,"Wrong sample");
  const byId=new Map(ids.map(id=>[id,new Map()]));
  for(const r of parsed[0]){const raw=["raw_pct_A","raw_pct_B","raw_pct_C"].map(k=>Number(r[k])),sum=raw.reduce((s,x)=>s+x,0),d=p(r);check(raw.every(x=>Number.isFinite(x)&&x>=0&&x<=100)&&sum>=80&&sum<=120&&d.every((x,i)=>Math.abs(x-raw[i]/sum)<1e-8),"Human cleaning mismatch");const m=byId.get(r.participant_id);check(!m.has(r.trial_id),"Duplicate participant trial");m.set(r.trial_id,d);}
  for(const m of byId.values())check(m.size===12,"Missing human trial");
  const dist=groups.map((m,i)=>new Map((i===0?matched:expected).map(k=>{const a=m.get(k);check(a&&a.length===[15,1,1,6,6,6][i],"Incomplete trial "+k);if(i>=3)check([...new Set(a.map(r=>r.answer_order))].sort().join(",")==="ABC,ACB,BAC,BCA,CAB,CBA","Missing permutations");return [k,avg(a.map(p))];})));
  const P=(i,s,t,n,h=dist[0])=>(i===0?h:dist[i]).get(key(s,t,n));
  const S=p=>p[1]-p[2];
  const J=(p,q)=>{const m=p.map((x,i)=>(x+q[i])/2),kl=a=>a.reduce((s,x,i)=>s+(x===0?0:x*Math.log2(x/m[i])),0);return Math.max(0,(kl(p)+kl(q))/2);};
  const oracle={};for(const t of ["AB","AC","mixed","homogeneous"]){const a=parse(inputs[6]).filter(r=>r.pattern===t).map(r=>["true_p_A","true_p_B","true_p_C"].map(k=>Number(r[k])));check(a.length===6,"Bag design missing");oracle[t]=norm([0,1,2].map(j=>mean(a.map(x=>x[0]*x[j]))));}
  check(Math.abs(oracle.AB[1]-.415)<1e-9&&oracle.homogeneous[0]===1,"Unexpected oracle");
  let seed=9662026;const rand=()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
  const B=2000,boots=Array.from({length:B},()=>{const sample=ids.map(()=>ids[Math.floor(rand()*ids.length)]);return new Map(matched.map(k=>[k,avg(sample.map(id=>byId.get(id).get(k)))]));});
  const quant=(a,q)=>{const j=(a.length-1)*q,i=Math.floor(j);return a[i]+(j-i)*(a[Math.min(i+1,a.length-1)]-a[i]);};
  const rows=[];
  function add(figure,metric,i,s,t,n,fn,human=i===0){let v=fn(dist[0]),lo="",hi="";if(human){const a=boots.map(fn).sort((a,b)=>a-b);lo=quant(a,.025);hi=quant(a,.975);}check(Number.isFinite(v),"Nonfinite metric");rows.push([figure,metric,names[i],s,t,n,v,lo,hi]);}
  for(let i=0;i<6;i++){
    for(const [s,t] of conditions)for(let n=0;n<=6;n++)if(P(i,s,t,n)){
      for(let j=0;j<3;j++)add(1,"p_"+"ABC"[j],i,s,t,n,h=>P(i,s,t,n,h)[j]);
      if(s==="associated"&&["AB","AC"].includes(t))add(4,"preference",i,s,t,n,h=>S(P(i,s,t,n,h)));
    }
    for(const n of (i===0?[0,6]:[0,1,2,3,4,5,6]))add(2,"oracle_jsd",i,"all","all",n,h=>mean(conditions.map(([s,t])=>J(P(i,s,t,n,h),oracle[t]))));
    for(const s of ["associated","neutral"]){
      add(2,"homogeneity_contrast",i,s,"homogeneous-minus-mixed",6,h=>P(i,s,"homogeneous",6,h)[0]-P(i,s,"mixed",6,h)[0]);
      add(3,"baseline_preference",i,s,"baseline",0,h=>S(P(i,s,"",0,h)));
      add(4,"AB_preference_change",i,s,"AB",6,h=>S(P(i,s,"AB",6,h))-S(P(i,s,"",0,h)));
    }
    add(3,"baseline_semantic_contrast",i,"difference","baseline",0,h=>S(P(i,"associated","",0,h))-S(P(i,"neutral","",0,h)));
    add(4,"AB_AC_contrast",i,"associated","AB-minus-AC",6,h=>S(P(i,"associated","AB",6,h))-S(P(i,"associated","AC",6,h)));
    if(i===0)continue;
    add(5,"human_jsd",i,"all","all",12,h=>mean(matched.map(k=>J(dist[i].get(k),h.get(k)))),true);
    for(const [s,t] of [["associated","baseline"],["neutral","baseline"],...conditions]){const ks=matched.filter(k=>k.startsWith(`${s}_${t}_`));add(5,"human_jsd_condition",i,s,t,ks.length,h=>mean(ks.map(k=>J(dist[i].get(k),h.get(k)))),true);}
    const ks=matched.filter(k=>!k.includes("_baseline_"));
    add(5,"change_mae",i,"all","all",10,h=>mean(ks.map(k=>{const b=key(k.split("_")[0],"",0),a=dist[i].get(k),a0=dist[i].get(b),z=h.get(k),z0=h.get(b);return mean(a.map((x,j)=>Math.abs((x-a0[j])-(z[j]-z0[j]))));})),true);
  }
  return {csv:"figure,metric,learner,semantic,pattern,n_bags,value,ci_low,ci_high\n"+rows.map(r=>r.join(",")).join("\n")+"\n",oracle,matched,rows};
}
const r=calculate(inputs.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")));
fs.mkdirSync(path.join(__dirname,"figures"),{recursive:true});
fs.writeFileSync(path.join(__dirname,"figures/analysis_metrics.csv"),r.csv);
console.log("Oracle:",r.oracle,"Matched trials:",r.matched,"Metrics:",r.rows.length);
