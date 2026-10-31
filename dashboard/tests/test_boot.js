// Execute the whole frontend against a small DOM/API substitute to catch broken IDs and startup errors.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(__dirname+'/../web/index.html','utf8');
const source=fs.readFileSync(__dirname+'/../web/app.js','utf8');
const nodes={};
function element(id) {
  return {id,value:'',hidden:id==='global-error',textContent:'',disabled:false,dataset:{screen:id},
    classList:{toggle(){}},addEventListener(){},setAttribute(){},querySelectorAll(){return []},querySelector(){return null},
    set innerHTML(text) {
      this._html=text;
      if (/<option/.test(text)) this.value=(text.match(/<option value="([^"]*)"/)||[])[1]||'';
      for (const match of text.matchAll(/<[a-z][^>]*\bid="([^"]+)"[^>]*>/g)) {
        nodes[match[1]]=element(match[1]);nodes[match[1]].value=(match[0].match(/value="([^"]+)"/)||[])[1]||'';
      }
    },get innerHTML(){return this._html||'';}};
}
for (const match of html.matchAll(/\bid="([^"]+)"/g)) {
  assert(!nodes[match[1]],'Duplicate HTML ID: '+match[1]);nodes[match[1]]=element(match[1]);
}
const modelIds=['xgboost','behavioral_xgboost','graph_xgboost','logistic','forest','catboost','lightgbm','lightgbm_extended','graphsage','gcn','gat','risk_rules','fixed_rules'];
const datasets=['paysim','paysim_no_balance','ieee_cis','elliptic_pre','elliptic'].map(id=>({id,name:id,ready:true,description:'Dataset '+id}));
const models=modelIds.map(id=>({id,name:id,kind:['graphsage','gcn','gat'].includes(id)?'gnn':id==='logistic'?'logistic':id==='forest'?'forest':id==='fixed_rules'?'fixed':id==='risk_rules'?'rules':'boosting',datasets:datasets.map(d=>d.id),method:'Method',features:'Features',summary:'Summary'}));
const docs=id=>({id,name:id,description:'Description',notes:['Note'],files:[],models:[],fields:[{name:'feature_1',group:'local',role:'input',source:'source.csv',description:'Known anonymous field'}]});
const context={console,Intl,URLSearchParams,Map,Set,Date,Math,Number,String,performance:{now:()=>0},
 location:{hash:''},window:{addEventListener(){}},matchMedia:()=>({matches:true}),setInterval(){},setTimeout,clearTimeout,
 document:{documentElement:{dataset:{}},getElementById:id=>{assert(nodes[id],'Missing DOM element: '+id);return nodes[id]},addEventListener(){},querySelector(){return null},querySelectorAll:selector=>selector==='.screen'?['overview','models','train','data'].map(id=>nodes[id]):[]},
 fetch:async url=>({ok:true,json:async()=>url==='/api/session'?{token:'test',models,datasets,workers:1}:url==='/api/runs'||url==='/api/ensembles'?{runs:[]}:url==='/api/ensemble-options'?{datasets:Object.fromEntries(datasets.map(d=>[d.id,models.map(m=>({model:m.id,run:null}))]))}:url.startsWith('/api/data')?{splits:[],timeline:[],documentation:docs(url.includes('dataset=')?url.split('dataset=')[1]:'paysim')}:{} })};
vm.createContext(context);
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
vm.runInContext(fs.readFileSync(__dirname+'/../web/ensemble.js','utf8'),context);
vm.runInContext(source,context);
(async()=>{
 await new Promise(resolve=>setImmediate(resolve));
 assert(nodes['global-error'].hidden,nodes['global-error'].textContent);
 assert(nodes['model-select'].innerHTML.includes('fixed_rules'));
 for (const model of modelIds) {
   nodes['model-select'].value=model;context.updateFields();
   assert(nodes['model-description'].innerHTML.includes('Method'));
 }
 for (const dataset of datasets) {
   context.location.hash='#data/'+dataset.id;context.screen();
   await new Promise(resolve=>setImmediate(resolve));
   assert.strictEqual(nodes['data-title'].textContent,dataset.id);
   assert(nodes['feature-dictionary'].innerHTML.includes('feature_1'));
 }
 context.location.hash='#ensembles';context.screen();await new Promise(resolve=>setImmediate(resolve));
 assert(nodes['ensemble-progress'].textContent.includes('Henüz'));
 console.log('Full frontend startup, 13 model forms and five dataset routes passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
