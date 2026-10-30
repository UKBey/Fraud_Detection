const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync(__dirname + '/../web/app.js','utf8');
const elements = Object.fromEntries(['model-select','dataset-select','device','parameter-fields','dataset-note','start-training','model-description','run-scope','workers','form-message'].map(id => [id,{value:'',innerHTML:'',textContent:'',disabled:false}]));
const state = {models:[{id:'fixed_rules',kind:'fixed',name:'Fixed',summary:'No training',method:'Fixed threshold',features:'Semantic'},
                      {id:'gcn',kind:'gnn',name:'GCN',method:'Normalized graph',features:'Graph'}],
               datasets:[{id:'elliptic',ready:true,description:'Snapshot'}],starting:false,token:'token'};
const requests=[];
const context={state,$:id=>elements[id],esc:String,input:(key,...args)=>key+' '+args.join(' '),refresh:async()=>{},
  api:async(path,options)=>{requests.push({path,payload:JSON.parse(options.body)});return {runs:[{id:'queued'}],errors:[],workers:2};}};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('function parameterKeys('),source.indexOf('function updateDatasetModels()')),context);
vm.runInContext(source.slice(source.indexOf('async function submitTraining('),source.indexOf('async function start()')),context);
elements['dataset-select'].value='elliptic';elements['model-select'].value='fixed_rules';
context.updateFields();
assert.strictEqual(elements['parameter-fields'].innerHTML,'');
assert(!elements.device.innerHTML.includes('CUDA'));
assert(elements['model-description'].innerHTML.includes('Fixed threshold'));
elements['model-select'].value='gcn';context.updateFields();
assert(elements['parameter-fields'].innerHTML.includes('epochs'));
assert(elements.device.innerHTML.includes('CUDA'));
elements['model-select'].value='fixed_rules';elements.device.value='cpu';elements.workers.value='2';
(async()=>{
  for (const scope of ['single','model_all_datasets','dataset_all_models']) {
    elements['run-scope'].value=scope;
    await context.submitTraining({preventDefault(){}});
    assert.strictEqual(requests.at(-1).path,'/api/batch');
    assert.strictEqual(requests.at(-1).payload.scope,scope);
    assert.deepStrictEqual(requests.at(-1).payload.parameters,{device:'cpu'});
    assert.strictEqual(state.selected,'queued');assert.strictEqual(state.starting,false);
  }
  console.log('Shared model controls and all three training scopes passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
