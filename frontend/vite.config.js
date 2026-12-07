import { readFile } from 'node:fs/promises';
import { defineConfig } from 'vite';
import tailwindcss from '@tailwindcss/vite';

const samples = new Map([
  ['/demo-samples/normal.png', new URL('../ml_pipeline/data/demo-normal.png', import.meta.url)],
  ['/demo-samples/pneumonia.png', new URL('../ml_pipeline/data/demo.png', import.meta.url)]
]);

function localSamples(server) {
  server.middlewares.use(async (request, response, next) => {
    const sample = samples.get(request.url?.split('?')[0]);
    if (request.method !== 'GET' || !sample) return next();
    try {
      const image = await readFile(sample);
      response.writeHead(200, {'Content-Type': 'image/png', 'Cache-Control': 'no-store'});
      response.end(image);
    } catch {
      response.writeHead(404);
      response.end();
    }
  });
}

export default defineConfig({
  plugins: [tailwindcss(), {
    name: 'local-research-samples',
    configureServer: localSamples,
    configurePreviewServer: localSamples
  }],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
  preview: { host: '127.0.0.1', proxy: { '/api': 'http://127.0.0.1:8000' } }
});
