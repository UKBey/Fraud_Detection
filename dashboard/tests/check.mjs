import { readFile } from 'node:fs/promises';

const files = ['index.html', 'styles.css', 'app.js', 'ensemble.js'];
const contents = await Promise.all(files.map(file => readFile(new URL("../web/" + file, import.meta.url), 'utf8')));
for (const required of ['overview', 'models', 'train', 'data', 'model-description', 'model_all_datasets', 'dataset_all_models', 'feature-dictionary', 'history-dataset', 'history-sort-date', 'history-sort-f1_score', 'history-sort-pr_auc_average_precision']) {
  if (!contents.join('\n').includes(required)) throw new Error(`Missing dashboard content: ${required}`);
}
if (contents.join('\n').includes('live-threshold')) throw new Error('Removed live threshold panel is still referenced.');
if (contents[0].includes('id="history-sort"')) throw new Error('Sorting dropdown must be replaced by column headers.');
console.log('Dashboard structure check passed.');
