var MODEL=null;
function mlp(x){var a=x.map(function(u,k){return (u-MODEL.mean[k])/MODEL.scale[k]});
for(var l=0;l<MODEL.W.length;l++){var W=MODEL.W[l],b=MODEL.b[l],o=[];
for(var j=0;j<b.length;j++){var s=b[j];for(var k=0;k<a.length;k++)s+=a[k]*W[k][j];o.push(l<MODEL.W.length-1?Math.max(0,s):s)}a=o}return a[0]}
fetch('model.json').then(function(r){return r.ok?r.json():null}).then(function(m){if(m){MODEL=m;sim()}}).catch(function(){});

var $=function(id){return document.getElementById(id)};
// tabs
document.querySelectorAll('#tabs button').forEach(function(b){b.onclick=function(){
  document.querySelectorAll('#tabs button').forEach(function(x){x.setAttribute('aria-selected',x===b)});
  ['overview','soc','soh','sim','data'].forEach(function(s){$(s).hidden=(s!==b.dataset.t)});
  if(b.dataset.t==='sim')sim();
}});
// SoC data
var SOC=[{m:'DNN',MAE:.027,MSE:.001,RMSE:.033,R2:.986,EV:.994},{m:'CNN',MAE:.021,MSE:.001,RMSE:.028,R2:.990,EV:.993},{m:'LSTM',MAE:.0489,MSE:null,RMSE:.0717,R2:null,EV:null},{m:'XGBoost',MAE:.026,MSE:.001,RMSE:.032,R2:.987,EV:.993}];
var metrics=[['MAE','MAE',true],['RMSE','RMSE',true],['R2','R²',false],['EV','Explained variance',false]];
var cur='MAE';
function bars(el,rows,key,lower,digits){
  var vals=rows.filter(function(r){return r[key]!=null}).map(function(r){return r[key]});
  var best=lower?Math.min.apply(null,vals):Math.max.apply(null,vals);
  var max=Math.max.apply(null,vals);
  $(el).innerHTML=rows.map(function(r){var v=r[key];
    if(v==null)return '<div class="row"><span>'+r.m+'</span><span class="mut">not reported</span><span class="val">—</span></div>';
    var w=lower?(v/max*100):((v-0.9*Math.min.apply(null,vals))/(max-0.9*Math.min.apply(null,vals)+1e-9))*70+30;
    return '<div class="row"><span>'+r.m+'</span><div class="track"><div class="fill'+(v===best?' best':'')+'" style="width:'+w+'%"></div></div><span class="val">'+v.toFixed(digits)+'</span></div>'}).join('');
}
function renderSoc(){
  $('socseg').innerHTML=metrics.map(function(m){return '<button aria-selected="'+(m[0]===cur)+'" data-k="'+m[0]+'">'+m[1]+'</button>'}).join('');
  $('socseg').querySelectorAll('button').forEach(function(b){b.onclick=function(){cur=b.dataset.k;renderSoc()}});
  var mm=metrics.filter(function(m){return m[0]===cur})[0];
  bars('socbars',SOC,cur,mm[2],cur==='MAE'||cur==='RMSE'?4:3);
}
renderSoc();
$('soctable').innerHTML='<tr><th>Model</th><th>MAE</th><th>MSE</th><th>RMSE</th><th>R²</th><th>Expl. var.</th></tr>'+SOC.map(function(r){var f=function(x){return x==null?'—':x};return '<tr><td>'+r.m+'</td><td>'+f(r.MAE)+'</td><td>'+f(r.MSE)+'</td><td>'+f(r.RMSE)+'</td><td>'+f(r.R2)+'</td><td>'+f(r.EV)+'</td></tr>'}).join('');
bars('sohbars',[{m:'DNN',RMSE:.0275},{m:'CNN',RMSE:.055},{m:'LSTM',RMSE:.088},{m:'XGBoost',RMSE:null}],'RMSE',true,4);

// simulator
var OCV=[[3.0,0],[3.3,5],[3.5,20],[3.6,35],[3.7,50],[3.8,62],[3.9,73],[4.0,84],[4.1,93],[4.2,100]];
function ocvToSoc(v){if(v<=3)return 0;for(var k=1;k<OCV.length;k++){if(v<=OCV[k][0]){var a=OCV[k-1],b=OCV[k];return a[1]+(b[1]-a[1])*(v-a[0])/(b[0]-a[0])}}return 100}
function soh(c,T){return Math.max(50,100-0.014*c*(1+Math.max(0,T-25)*0.05+Math.max(0,10-T)*0.02))}
var R=0.05;
function sim(){
  var v=+$('v').value,i=+$('i').value,T=+$('t').value,c=+$('c').value;
  $('vv').textContent=v.toFixed(2)+' V';$('ii').textContent=i.toFixed(1)+' A';$('tt').textContent=T+' °C';$('cc').textContent=c;
  var s=MODEL?Math.min(100,Math.max(0,mlp([v,i,T])*100)):ocvToSoc(v+i*R),h=soh(c,T),q=i*i*R;
  $('socv').textContent=s.toFixed(1)+'%';$('sohv').textContent=h.toFixed(1)+'%';$('heat').textContent=q.toFixed(1)+' W';
  var g=$('socg');g.style.width=s+'%';g.style.background=s<15?'var(--bad)':s<30?'var(--warn)':'var(--acc)';
  var hg=$('sohg');hg.style.width=h+'%';hg.style.background=h<80?'var(--bad)':h<88?'var(--warn)':'var(--acc2)';
  var st=$('status'),msg,cls;
  if(T>=55||(T>=45&&q>4)){msg='Critical: derate power and trip contactor if it persists';cls='cr'}
  else if(T>=45){msg='Hot: reduce power and run maximum cooling';cls='wm'}
  else if(T>=35){msg='Warm: activate active cooling';cls='wm'}
  else if(T<0){msg='Cold: limit charging and pre-heat the pack';cls='wm'}
  else if(T<15){msg='Cool: reduced power, gentle warm-up';cls='wm'}
  else{msg='Optimal thermal window (15–35 °C)';cls='ok'}
  if(h<80){msg+=' · SoH below 80%: end of life';if(cls==='ok')cls='wm'}
  if(s<10)msg+=' · Very low SoC';
  $('modelnote').textContent=MODEL?'SoC source: your trained neural network (model.json), running in the browser.':'SoC source: rule-based demo (add model.json to use your trained model).';st.className='status '+cls;st.textContent=msg;
  var pts=[],X=function(x){return 40+x/1500*540},Y=function(y){return 210-(y-50)/50*190};
  for(var k=0;k<=1500;k+=30)pts.push(X(k).toFixed(1)+','+Y(soh(k,T)).toFixed(1));
  $('chart').innerHTML='<line x1="40" y1="'+Y(80)+'" x2="580" y2="'+Y(80)+'" stroke="var(--bad)" stroke-dasharray="5 4"/>'+
   '<polyline fill="none" stroke="var(--acc)" stroke-width="3" points="'+pts.join(' ')+'"/>'+
   '<circle cx="'+X(c)+'" cy="'+Y(h)+'" r="6" fill="var(--acc2)"/>'+
   '<line x1="40" y1="210" x2="580" y2="210" stroke="var(--line)"/><line x1="40" y1="20" x2="40" y2="210" stroke="var(--line)"/>'+
   '<text x="40" y="228" font-size="11" fill="var(--mut)">0</text><text x="540" y="228" font-size="11" fill="var(--mut)">1500 cycles</text>'+
   '<text x="4" y="24" font-size="11" fill="var(--mut)">100%</text><text x="10" y="'+(Y(80)-4)+'" font-size="11" fill="var(--bad)">80%</text>';
}
['v','i','t','c'].forEach(function(id){$(id).oninput=sim});
