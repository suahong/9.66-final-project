// Node.js >=18; run node plot_results.js after node analyze_results.js.
const fs=require("node:fs"),path=require("node:path");
function plot(csv){
  const [h,...r]=csv.trim().split(/\r?\n/).map(x=>x.split(","));
  const rows=r.map(a=>Object.fromEntries(h.map((k,i)=>[k,a[i]])));
  const names=["Human","Bayes basic","Bayes pairs","Qwen 0.5B","Qwen 3B","Qwen 7B"],short=["Human","Basic","Pairs","0.5B","3B","7B"];
  const colors=["#20242b","#64748b","#96713b","#5194c2","#008779","#7956a4"],objs=["#0072B2","#009E73","#D55E00"],sem=["#7855a3","#288c85"];
  const conditions=[["associated","AB"],["associated","AC"],["neutral","AB"],["associated","mixed"],["neutral","mixed"],["associated","homogeneous"],["neutral","homogeneous"]];
  const ss=["associated","neutral"], ns=[0,1,2,3,4,5,6], files={};
  const find=(m,i,s,t,n,scale=1)=>{const a=rows.find(x=>x.metric===m&&x.learner===names[i]&&x.semantic===s&&x.pattern===t&&Number(x.n_bags)===n);if(!a)return null;return {v:+a.value*scale,...(a.ci_low!==""?{lo:+a.ci_low*scale,hi:+a.ci_high*scale}:{})};};
  const must=(...a)=>{const v=find(...a);if(!v)throw Error("Missing metric "+a.join(" "));return v;};
  const f=x=>Number(x.toFixed(3)), esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  function canvas(w,h,title,sub){
    const a=[`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img"><title>${esc(title)}</title><desc>${esc(sub)}</desc><rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial,Helvetica,sans-serif;fill:#263244}.title{font-size:25px;font-weight:700}.sub{font-size:13px;fill:#526071}.panel{font-size:16px;font-weight:700}.label{font-size:13px}.tick{font-size:11px;fill:#596575}.tiny{font-size:10px;fill:#465467}</style>`];
    const add=s=>a.push(s);
    const txt=(x,y,s,cls="label",anchor="start",extra="")=>add(`<text x="${f(x)}" y="${f(y)}" class="${cls}" text-anchor="${anchor}" ${extra}>${esc(s)}</text>`);
    const line=(x,y,X,Y,col="#dce2e9",width=1,dash="")=>add(`<line x1="${f(x)}" y1="${f(y)}" x2="${f(X)}" y2="${f(Y)}" stroke="${col}" stroke-width="${width}"${dash?` stroke-dasharray="${dash}"`:""}/>`);
    const rect=(x,y,w,h,col)=>add(`<rect x="${f(x)}" y="${f(y)}" width="${f(w)}" height="${f(Math.max(0,h))}" fill="${col}" rx="1"/>`);
    const dot=(x,y,col,r=3.2)=>add(`<circle cx="${f(x)}" cy="${f(y)}" r="${r}" fill="${col}" stroke="white" stroke-width=".65"/>`);
    const path=(pts,col,dash="")=>{if(pts.length>1)add(`<path d="${pts.map(([x,y],i)=>`${i?"L":"M"}${f(x)} ${f(y)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"${dash?` stroke-dasharray="${dash}"`:""}/>`);};
    const err=(x,y,z,col)=>{line(x,y,x,z,col,1.25);line(x-3,y,x+3,y,col,1.25);line(x-3,z,x+3,z,col,1.25);};
    const legend=(x,y,items,step=145)=>items.forEach(([label,col,dash],i)=>{line(x+i*step,y-4,x+19+i*step,y-4,col,2.5,dash);dot(x+9+i*step,y-4,col,3);txt(x+25+i*step,y,label);});
    txt(25,35,title,"title");txt(25,57,sub,"sub");
    return {txt,line,rect,dot,path,err,legend,done:()=>a.join("\n")+"\n</svg>\n"};
  }
  function axes(c,x,y,w,h,min,max,ticks,xt=[],showY=true){
    const X=n=>x+n*w/6,Y=v=>y+h-(v-min)*h/(max-min);
    for(const t of ticks){c.line(x,Y(t),x+w,Y(t),t===0?"#a5afbb":"#e0e6ec",t===0?1.25:1);if(showY)c.txt(x-6,Y(t)+4,t,"tick","end");}
    c.line(x,y,x,y+h,"#9aa6b2");c.line(x,y+h,x+w,y+h,"#9aa6b2");
    for(const n of xt){c.line(X(n),y+h,X(n),y+h+4,"#9aa6b2");c.txt(X(n),y+h+16,n,"tick","middle");}
    return {X,Y};
  }
  function series(c,a,points,col,connect=true,dash="",r=3){
    const pts=points.filter(x=>x[1]);if(connect)c.path(pts.map(([n,e])=>[a.X(n),a.Y(e.v)]),col,dash);
    for(const [n,e] of pts){if(e.lo!==undefined)c.err(a.X(n),a.Y(e.lo),a.Y(e.hi),col);c.dot(a.X(n),a.Y(e.v),col,r);}
  }
  function bars(c,x,y,w,h,min,max,ticks,labels,sets,fmt=v=>Math.abs(v)<.05?"0.0":v.toFixed(1)){
    const a=axes(c,x,y,w,h,min,max,ticks),g=w/labels.length,bw=Math.min(48,g*.67/sets.length);
    labels.forEach((l,i)=>{
      const mid=x+(i+.5)*g;c.txt(mid,y+h+19,l,"tick","middle");
      sets.forEach((s,j)=>{const e=s.values[i],xx=mid+(j-(sets.length-1)/2)*(bw+4),base=a.Y(0),v=a.Y(e.v);c.rect(xx-bw/2,Math.min(base,v),bw,Math.abs(base-v),s.color);
        if(e.lo!==undefined)c.err(xx,a.Y(e.lo),a.Y(e.hi),"#253244");const edge=e.v>=0?Math.max(e.v,e.hi??e.v):Math.min(e.v,e.lo??e.v);c.txt(xx,a.Y(edge)+(e.v>=0?-6:13),fmt(e.v),"tiny","middle");
      });
    });
  }
  const grouped=(m,t,n)=>ss.map((s,j)=>({color:sem[j],values:names.map((_,i)=>must(m,i,s,t,n,100))}));
  // 1: raw prediction trajectories. Each column is a learner, each row a condition.
  {
    const c=canvas(1470,1240,"Figure 1 | Predictive distributions across evidence levels","Object A is the observed object. Human points: mean and pointwise 95% participant-bootstrap intervals (N = 15).");
    c.legend(170,85,[["A: observed",objs[0]],["B",objs[1]],["C",objs[2]]],155);
    c.txt(18,112,"Probability (%)","sub");
    names.forEach((n,i)=>c.txt(165+i*210+90,112,n,"panel","middle"));
    conditions.forEach(([s,t],j)=>{
      c.txt(15,155+j*152,s==="associated"?"Associated":"Neutral");
      c.txt(15,173+j*152,t);
      names.forEach((_,i)=>{const a=axes(c,165+i*210,130+j*152,180,111,0,100,[0,50,100],[0,3,6],i===0);["A","B","C"].forEach((k,z)=>series(c,a,ns.map(n=>[n,find("p_"+k,i,s,t,n,100)]),objs[z],i!==0,"",i===0?3.8:2.4));});
    });
    c.txt(800,1217,"Number of context bags","label","middle");
    files["figure_1_learning_curves.svg"]=c.done();
  }
  // 2: distance to known structure and homogeneity sensitivity.
  {
    const c=canvas(1250,590,"Figure 2 | Acquisition of statistical overhypotheses","Oracle knows the true bag-type mixture; lower Jensen–Shannon divergence (JSD) indicates closer predictions.");
    c.txt(32,98,"A   Divergence from oracle","panel");c.txt(660,98,"B   Homogeneous − mixed P(A), six bags","panel");
    const a=axes(c,70,135,505,330,0,1,[0,.25,.5,.75,1],ns);
    names.forEach((_,i)=>series(c,a,ns.map(n=>[n,find("oracle_jsd",i,"all","all",n)]),colors[i],i!==0,i===1?"5 4":i===2?"2 3":"",i===0?4.8:3));
    c.txt(70,119,"Mean across seven fixed conditions; human at 0 and 6 only","sub");
    c.txt(320,502,"Context bags","label","middle");
    bars(c,710,135,495,330,-30,80,[-20,0,20,40,60,80],short,grouped("homogeneity_contrast","homogeneous-minus-mixed",6));
    c.txt(957,502,"Difference (percentage points)","label","middle");
    c.legend(34,533,names.slice(0,3).map((n,i)=>[n,colors[i],i===1?"5 4":i===2?"2 3":""]),180);
    c.legend(34,557,names.slice(3).map((n,i)=>[n,colors[i+3]]),180);
    c.legend(790,533,[["Associated",sem[0]],["Neutral",sem[1]]],165);
    files["figure_2_overhypothesis_acquisition.svg"]=c.done();
  }
  {
    const c=canvas(920,510,"Figure 3 | Baseline object preferences","B − C after one test draw of A, before any context bags (percentage points).");
    bars(c,75,105,790,330,-20,40,[-20,-10,0,10,20,30,40],short,grouped("baseline_preference","baseline",0));
    c.legend(270,487,[["Associated",sem[0]],["Neutral",sem[1]]],170);
    files["figure_3_baseline_preferences.svg"]=c.done();
  }
  {
    const c=canvas(1280,925,"Figure 4 | Semantic associations and statistical evidence","Positive B − C favors toothpaste in associated trials and blue over green in neutral trials.");
    const col=["#0072B2","#D55E00"];
    c.txt(30,92,"A   Aligned vs conflicting co-occurrence: B − C (percentage points)","panel");
    c.legend(858,90,[["Aligned AB",col[0]],["Conflicting AC",col[1]]],160);
    names.forEach((n,i)=>{const x=72+i%3*410,y=132+Math.floor(i/3)*220;c.txt(x+158,y-14,n,"panel","middle");const a=axes(c,x,y,315,157,-100,100,[-100,-50,0,50,100],[0,3,6]);["AB","AC"].forEach((t,j)=>series(c,a,ns.map(n=>[n,find("preference",i,"associated",t,n,100)]),col[j],i!==0,"",i===0?4:3));});
    c.txt(635,549,"Context bags","label","middle");
    c.txt(30,588,"B   AB − AC preference contrast, six bags","panel");
    c.txt(650,588,"C   AB change from baseline: matched evidence","panel");
    bars(c,73,625,520,235,-50,60,[-50,-25,0,25,50],short,[{color:"#397f98",values:names.map((_,i)=>must("AB_AC_contrast",i,"associated","AB-minus-AC",6,100))}]);
    const sets=grouped("AB_preference_change","AB",6);
    const all=sets.flatMap(s=>s.values),lo=Math.min(-30,Math.floor(Math.min(...all.map(e=>e.lo??e.v))/10)*10-10),hi=Math.max(40,Math.ceil(Math.max(...all.map(e=>e.hi??e.v))/10)*10+10);
    const ticks=[];for(let t=Math.ceil(lo/20)*20;t<=hi;t+=20)ticks.push(t);
    bars(c,704,625,530,235,lo,hi,ticks,short,sets);
    c.txt(330,904,"Percentage points","label","middle");c.legend(790,904,[["Associated",sem[0]],["Neutral",sem[1]]],165);
    files["figure_4_semantic_statistical_conflict.svg"]=c.done();
  }
  {
    const c=canvas(1280,715,"Figure 5 | Correspondence with human judgments","Matched trials only; confidence intervals reflect resampling human participants, not model or stimulus uncertainty.");
    c.txt(30,97,"A   Overall JSD from human mean","panel");c.txt(660,97,"C   MAE in changes from baseline","panel");
    const v=names.slice(1).map((_,j)=>must("human_jsd",j+1,"all","all",12)),d=names.slice(1).map((_,j)=>must("change_mae",j+1,"all","all",10,100));
    bars(c,75,130,530,225,0,.3,[0,.1,.2,.3],short.slice(1),[{color:"#397f98",values:v}],x=>x.toFixed(3));
    bars(c,705,130,530,225,0,35,[0,10,20,30],short.slice(1),[{color:"#397f98",values:d}]);
    c.txt(340,395,"JSD (bits; lower is closer)","label","middle");c.txt(970,395,"Mean absolute error (percentage points; lower is closer)","label","middle");
    c.txt(30,440,"B   JSD by condition (mean over matched evidence levels)","panel");
    const g=[["associated","baseline"],["neutral","baseline"],...conditions],table=names.slice(1).map((_,j)=>g.map(([s,t])=>must("human_jsd_condition",j+1,s,t,t==="AB"||t==="AC"?2:1).v)),max=Math.max(.25,Math.ceil(Math.max(...table.flat())*10)/10);
    const x=166,y=490,cw=119,ch=32;
    g.forEach(([s,t],j)=>{c.txt(x+(j+.5)*cw,y-24,s==="associated"?"Assoc.":"Neutral","tick","middle");c.txt(x+(j+.5)*cw,y-9,t==="homogeneous"?"homog.":t,"tick","middle");});
    table.forEach((a,i)=>{c.txt(x-12,y+i*ch+21,names[i+1],"label","end");a.forEach((v,j)=>{const z=Math.min(1,v/max),col=`rgb(${Math.round(239-131*z)},${Math.round(246-91*z)},${Math.round(249-65*z)})`;c.rect(x+j*cw,y+i*ch,cw-2,ch-2,col);c.txt(x+(j+.5)*cw,y+i*ch+21,v.toFixed(3),"label","middle");});});
    c.txt(165,680,`Light = closer; dark = farther. Scale: 0–${max.toFixed(2)} bits. Panel A weights all 12 trials equally.`,"sub");
    files["figure_5_human_model_correspondence.svg"]=c.done();
  }
  return files;
}
const root=path.join(__dirname,"figures");
const files=plot(fs.readFileSync(path.join(root,"analysis_metrics.csv"),"utf8"));
for(const [name,svg] of Object.entries(files))fs.writeFileSync(path.join(root,name),svg);
console.log("Wrote",Object.keys(files));
