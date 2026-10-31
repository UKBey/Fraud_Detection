const assert=require('assert'),vm=require('vm'),fs=require('fs');
const source=fs.readFileSync(__dirname+'/../web/ensemble.js','utf8');
const models=Array.from({length:13},(_,i)=>({value:'model'+i,checked:true}));
const methods=['hard','soft','stacking'].map(value=>({value,checked:true}));
const elements=Object.fromEntries(['ensemble-min','ensemble-max','ensemble-dataset','ensemble-estimate','ensemble-start'].map(id=>[id,{value:'',textContent:'',disabled:false}]));
elements['ensemble-min'].value='1';elements['ensemble-max'].value='13';elements['ensemble-dataset'].value='all';
const context={state:{datasets:Array.from({length:5},(_,i)=>({id:String(i)}))},$:id=>elements[id],number:String,
 document:{querySelectorAll:selector=>selector.includes('data-ensemble-model')?models:methods}};
vm.createContext(context);vm.runInContext(source,context);
context.ensembleEstimate();
assert(elements['ensemble-estimate'].textContent.includes('8191'));
assert(elements['ensemble-estimate'].textContent.includes('122865'));
elements['ensemble-min'].value='2';elements['ensemble-max'].value='2';elements['ensemble-dataset'].value='paysim';
context.ensembleEstimate();assert(elements['ensemble-estimate'].textContent.includes('78 grup'));
assert(elements['ensemble-estimate'].textContent.includes('234 değerlendirme'));
methods.forEach(m=>m.checked=false);context.ensembleEstimate();assert(elements['ensemble-start'].disabled);
models.forEach(m=>m.checked=false);context.ensembleEstimate();assert(elements['ensemble-start'].disabled);
console.log('Ensemble group counts, three methods and five-dataset estimates passed.');
