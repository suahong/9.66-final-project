// Node.js >=18; run node analyze_results.js followed by node plot_results.js.
const fs=require("node:fs"),path=require("node:path");
function plot(csv){
 const [header,...lines]=csv.trim().split(/\r?\n/).map(l=>l.split(","));
 const rows=lines.map(r=>Object.fromEntries(header.map((k,i)=>[k,r[i]])));
 const names=["Human","Bayes basic","Bayes pairs","Qwen2.5-0.5B-Instruct","Qwen2.5-3B-Instruct","Qwen2.5-7B-Instruct"];
 const keys=["Human","Bayes basic","Bayes pairs","Qwen 0.5B","Qwen 3B","Qwen 7B"];
 const colors=["#202020","#0072B2","#56B4E9","#009E73","#D55E00","#8E5AA9"],dashes=["","6 4","2 3","","",""];
 const pair=["#3976A8","#D48742"],sem=["#7659A5","#25877F"],ns=[0,1,2,3,4,5,6];
 const find=(metric,i,s,p,n,scale=1)=>{const r=rows.find(x=>x.metric===metric&&x.learner===keys[i]&&x.semantic===s&&x.pattern===p&&+x.n_bags===n);if(!r)return null;return {v:+r.value*scale,...(r.ci_low!==""?{lo:+r.ci_low*scale,hi:+r.ci_high*scale}:{})};};
 const get=(...args)=>{const r=find(...args);if(!r||!Number.isFinite(r.v))throw Error("Missing metric: "+args.join(" "));return r;};
 const f=x=>+x.toFixed(3),esc=x=>String(x).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
 function canvas(w,h,desc){
  const a=[`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img"><title>${esc(desc)}</title><rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial,Helvetica,sans-serif;fill:#202b38}.axis{font-size:15px}.tick{font-size:13px;fill:#465463}.panel{font-size:16px;font-weight:bold}.legend{font-size:13px}.note{font-size:12px;fill:#526071}</style>`];
  const add=s=>a.push(s),txt=(x,y,s,cls="axis",anchor="start",extra="")=>add(`<text x="${f(x)}" y="${f(y)}" class="${cls}" text-anchor="${anchor}" ${extra}>${esc(s)}</text>`),
  line=(x,y,X,Y,color="#dce2e8",width=1,dash="")=>add(`<line x1="${f(x)}" y1="${f(y)}" x2="${f(X)}" y2="${f(Y)}" stroke="${color}" stroke-width="${width}"${dash?` stroke-dasharray="${dash}"`:""}/>`),
  rect=(x,y,w,h,c)=>add(`<rect x="${f(x)}" y="${f(y)}" width="${f(Math.max(0,w))}" height="${f(Math.max(0,h))}" fill="${c}" rx="1"/>`),
  dot=(x,y,c,r=4)=>add(`<circle cx="${f(x)}" cy="${f(y)}" r="${r}" fill="${c}" stroke="white" stroke-width=".8"/>`),
  path=(pts,c,dash)=>{if(pts.length>1)add(`<path d="${pts.map(([x,y],i)=>`${i?"L":"M"}${f(x)} ${f(y)}`).join(" ")}" fill="none" stroke="${c}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"${dash?` stroke-dasharray="${dash}"`:""}/>`);},
  herr=(lo,hi,y,c="#273343")=>{line(lo,y,hi,y,c,1.4);line(lo,y-4,lo,y+4,c,1.4);line(hi,y-4,hi,y+4,c,1.4);},
  verr=(x,lo,hi,c)=>{line(x,lo,x,hi,c,1.4);line(x-4,lo,x+4,lo,c,1.4);line(x-4,hi,x+4,hi,c,1.4);},
  swatch=(x,y,label,c)=>{rect(x,y-11,16,11,c);txt(x+23,y,label,"legend");},
  key=(x,y,i)=>{line(x,y-4,x+25,y-4,colors[i],2.4,dashes[i]);dot(x+12.5,y-4,colors[i],3.8);txt(x+32,y,names[i],"legend");};
  return {txt,line,rect,dot,path,herr,verr,swatch,key,done:()=>a.join("\n")+"\n</svg>\n"};
 }
 function horizontal(c,{x,y,w,h,min,max,ticks,learners,sets,axis,showNames=true,fmt=v=>Math.abs(v)<.05?"0":v.toFixed(1),numbers=false}){
  const X=v=>x+(v-min)/(max-min)*w,dy=h/learners.length;
  for(const t of ticks){c.line(X(t),y,X(t),y+h,t===0?"#8996a4":"#e3e8ee",t===0?1.35:1);c.txt(X(t),y+h+20,t,"tick","middle");}
  c.line(x,y+h,x+w,y+h,"#8996a4");c.line(x,y,x,y+h,"#8996a4");
  learners.forEach((i,k)=>{
   const mid=y+(k+.5)*dy;if(showNames)c.txt(x-11,mid+4,names[i],"tick","end");
   sets.forEach((s,j)=>{const e=s.values[k],barH=sets.length===1?23:16,yy=mid+(j-(sets.length-1)/2)*(barH+4),cl=s.color??colors[i];c.rect(Math.min(X(0),X(e.v)),yy-barH/2,Math.abs(X(e.v)-X(0)),barH,cl);
   if(e.lo!==undefined)c.herr(X(e.lo),X(e.hi),yy);
   if(numbers){const pos=e.v>=0?Math.max(e.v,e.hi??e.v):Math.min(e.v,e.lo??e.v);c.txt(X(pos)+(e.v>=0?5:-5),yy+4,fmt(e.v),"note",e.v>=0?"start":"end");}
   });
  });
  c.txt(x+w/2,y+h+45,axis,"axis","middle");
 }
 function trajectory(c,{x,y,w,h,min,max,ticks,axis,series,showY=true,groundTruth=null}){
  const X=n=>x+w*n/6,Y=v=>y+h-(v-min)/(max-min)*h;
  ticks.forEach(t=>{c.line(x,Y(t),x+w,Y(t),t===0?"#8996a4":"#e3e8ee",t===0?1.4:1,t===0&&min<0?"5 4":"");c.txt(x-9,Y(t)+4,t,"tick","end");});
  c.line(x,y,x,y+h,"#8996a4");c.line(x,y+h,x+w,y+h,"#8996a4");
  ns.forEach(n=>{c.line(X(n),y+h,X(n),y+h+5,"#8996a4");c.txt(X(n),y+h+20,n,"tick","middle");});
  c.txt(x+w/2,y+h+45,"Number of context bags","axis","middle");
  if(showY)c.txt(x-60,y+h/2,axis,"axis","middle",`transform="rotate(-90 ${x-60} ${y+h/2})"`);
  if(groundTruth!==null)c.line(x,Y(groundTruth),x+w,Y(groundTruth),"#4b5563",1.8,"9 5");
  for(const i of [1,2,3,4,5,0]){
   const pts=ns.map(n=>[n,series(i,n)]).filter(a=>a[1]);
   if(i!==0)c.path(pts.map(([n,e])=>[X(n),Y(e.v)]),colors[i],dashes[i]);
   for(const [n,e] of pts){if(e.lo!==undefined)c.verr(X(n),Y(e.lo),Y(e.hi),colors[i]);c.dot(X(n),Y(e.v),colors[i],i===0?5:3.3);}
  }
 }
 const all=[0,1,2,3,4,5],files={};
 // Figure 1: raw probability of repeating the object. Two panels, shared learner rows.
 {
  const c=canvas(1060,475,"Probability of drawing the observed object again after 6 context bags");
  c.txt(200,26,"A  Associated objects","panel");c.txt(650,26,"B  Neutral objects","panel");
  c.swatch(310,54,"Evenly mixed bags",pair[0]);c.swatch(505,54,"Homogeneous bags",pair[1]);
  for(const [j,s] of ["associated","neutral"].entries()){
   horizontal(c,{x:j===0?200:650,y:78,w:375,h:310,min:0,max:100,ticks:[0,25,50,75,100],learners:all,sets:["mixed","homogeneous"].map((p,k)=>({color:pair[k],values:all.map(i=>get("p_A",i,s,p,6,100))})),axis:j===0?"Probability of another toothbrush (%)":"Probability of another red marble (%)",showNames:j===0});
  }
  c.txt(10,68,"Learner","axis");c.txt(200,461,"Human bars: mean ± 95% participant-bootstrap confidence interval (N = 15).","note");
  files["figure_1_homogeneous_vs_mixed.svg"]=c.done();
 }
 // Figure 2: same 7 conditions for all points. Human observations only at 0 and 6.
 {
  const c=canvas(860,470,"Mean divergence from ground-truth distributions");
  trajectory(c,{x:100,y:30,w:705,h:300,min:0,max:.3,ticks:[0,.05,.1,.15,.2,.25,.3],axis:"Divergence from ground-truth distribution (JSD)",series:(i,n)=>find("oracle_jsd",i,"all","all",n)});
  all.forEach(i=>c.key(100+(i%3)*250,395+Math.floor(i/3)*23,i));
  c.txt(100,455,"Mean across 7 conditions. Human points at 0 and 6 bags only; lower values indicate closer predictions.","note");
  files["figure_2_divergence_from_true_predictions.svg"]=c.done();
 }
 // Figure 3: directly display probabilities for the alternatives; A is intentionally omitted.
 {
  const c=canvas(1060,475,"Predicted probabilities before observing context bags");
  c.txt(200,27,"A  After drawing a toothbrush","panel");c.txt(650,27,"B  After drawing a red marble","panel");
  c.swatch(200,54,"Toothpaste",pair[0]);c.swatch(365,54,"Eraser",pair[1]);c.swatch(650,54,"Blue marble",pair[0]);c.swatch(815,54,"Green marble",pair[1]);
  for(const [j,s] of ["associated","neutral"].entries()){
   horizontal(c,{x:j===0?200:650,y:78,w:375,h:310,min:0,max:60,ticks:[0,15,30,45,60],learners:all,sets:["B","C"].map((p,k)=>({color:pair[k],values:all.map(i=>get("p_"+p,i,s,"AB",0,100))})),axis:"Predicted probability (%)",showNames:j===0});
  }
  c.txt(10,68,"Learner","axis");c.txt(200,461,"0 context bags; probability of repeating the observed object is not displayed. Human bars: mean ± 95% CI.","note");
  files["figure_3_baseline_preferences.svg"]=c.done();
 }
 // Figure 4: preference at every tested evidence level, not difference from baseline.
 {
  const c=canvas(1160,492,"Preference for toothpaste over eraser under aligned and conflicting statistical evidence");
  c.txt(115,26,"A  AB co-occurrence overhypothesis (aligned)","panel");c.txt(670,26,"B  AC co-occurrence overhypothesis (conflicting)","panel");
  for(const [j,p] of ["AB","AC"].entries())trajectory(c,{x:j===0?115:670,y:45,w:445,h:275,min:-100,max:100,ticks:[-100,-50,0,50,100],axis:"Toothpaste − eraser probability (pp)",series:(i,n)=>find("preference",i,"associated",p,n,100),groundTruth:p==="AB"?24.5:-24.5});
  all.forEach(i=>c.key(115+(i%3)*315,390+Math.floor(i/3)*23,i));
  c.line(115,436,140,436,"#4b5563",1.8,"9 5");c.txt(147,440,"Ground-truth preference (+24.5 pp for AB; −24.5 pp for AC)","legend");
  c.txt(115,473,"Positive = favors toothpaste; negative = favors eraser; 0 = equal probability. Human points at 0, 3, and 6 bags.","note");
  files["figure_4_semantic_statistical_conflict.svg"]=c.done();
 }
 // Figure 5: same statistical evidence, different object identities.
 {
  const c=canvas(1160,492,"Preference trajectories under identical numerical evidence with different object sets");
  c.txt(115,26,"A  AB co-occurrence overhypothesis (associated)","panel");c.txt(670,26,"B  AB co-occurrence overhypothesis (neutral)","panel");
  for(const [j,s] of ["associated","neutral"].entries())trajectory(c,{x:j===0?115:670,y:45,w:445,h:275,min:-100,max:100,ticks:[-100,-50,0,50,100],axis:j===0?"Toothpaste − eraser probability (pp)":"Blue − green marble probability (pp)",series:(i,n)=>find("preference",i,s,"AB",n,100),groundTruth:24.5});
  all.forEach(i=>c.key(115+(i%3)*315,390+Math.floor(i/3)*23,i));
  c.line(115,436,140,436,"#4b5563",1.8,"9 5");c.txt(147,440,"Ground-truth preference (+24.5 pp for AB in both panels)","legend");
  c.txt(115,473,"Positive = favors the paired object; negative = favors the third object. Identical counts; human points at 0, 3, and 6 bags.","note");
  files["figure_5_matched_semantic_learning.svg"]=c.done();
 }
 // Figure 6: one simple human alignment plot.
 {
  const c=canvas(865,370,"Mean divergence from human predictions across 12 matched trials");
  const learners=all.slice(1),values=learners.map(i=>get("human_jsd",i,"all","all",12));
  c.txt(10,26,"Model","axis");
  horizontal(c,{x:200,y:35,w:600,h:235,min:0,max:.25,ticks:[0,.05,.10,.15,.20,.25],learners,sets:[{values}],axis:"Mean divergence from human predictions (JSD, bits)",fmt:v=>v.toFixed(3),numbers:true});
  c.txt(200,337,"12 matched trials, equally weighted. Lower values = closer to mean human predictions.","note");
  c.txt(200,354,"95% confidence intervals reflect participant sampling, not model variability.","note");
  files["figure_6_human_model_correspondence.svg"]=c.done();
 }
 return files;
}
const root=path.join(__dirname,"figures");
const outputs=plot(fs.readFileSync(path.join(root,"analysis_metrics.csv"),"utf8"));
for(const [name,svg] of Object.entries(outputs))fs.writeFileSync(path.join(root,name),svg);
console.log("Wrote",Object.keys(outputs));
