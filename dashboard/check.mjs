import { readFile } from 'node:fs/promises';

const files = ['index.html', 'styles.css', 'app.js'];
const contents = await Promise.all(files.map(file => readFile(new URL(file, import.meta.url), 'utf8')));
for (const required of ['overview', 'models', 'train', 'data', 'Full baseline', 'GraphSAGE']) {
  if (!contents.join('\n').includes(required)) throw new Error(`Missing dashboard content: ${required}`);
}
console.log('Dashboard structure check passed.');
