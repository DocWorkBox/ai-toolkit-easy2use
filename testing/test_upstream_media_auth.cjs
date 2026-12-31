// Run with node testing/test_upstream_media_auth.cjs; no server or model required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');
const ts = require('../ui/node_modules/typescript');

const root = path.resolve(__dirname, '..');
const env = { AI_TOOLKIT_AUTH: 'password', AI_TOOLKIT_READ_SECRET: 'launch-secret' };
let now = 100 * 12 * 60 * 60 * 1000;

class Response {
  constructor(body, options = {}) { this.body = body; this.status = options.status || 200; }
  static next() { return new Response(null); }
  static json(body, options) { return new Response(body, options); }
}

function load(relative, imports = {}) {
  const code = ts.transpileModule(fs.readFileSync(path.join(root, relative), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true },
  }).outputText;
  const sandbox = {
    exports: {}, Buffer, URL, TextEncoder, Uint8Array, crypto: webcrypto,
    process: { env }, Date: { now: () => now },
    require: name => Object.hasOwn(imports, name) ? imports[name] : require(name),
  };
  vm.runInNewContext(code, sandbox, { filename: relative });
  return sandbox.exports;
}

const request = (url, method = 'GET', bearer) => ({
  url, method, nextUrl: new URL(url, 'http://localhost'),
  headers: new Headers(bearer ? { Authorization: `Bearer ${bearer}` } : {}),
});
const cronRequest = (url, bearer) => ({ url, headers: bearer ? { authorization: `Bearer ${bearer}` } : {} });

async function main() {
  const edge = load('ui/src/server/readKey.ts');
  const cron = load('ui/cron/readKey.ts');
  const middleware = load('ui/src/middleware.ts', {
    'next/server': { NextResponse: Response }, '@/server/readKey': edge,
  }).middleware;
  const [current, previous] = await edge.getReadKeys();
  for (const key of [current, previous]) {
    assert.equal(await edge.isValidReadKey(key), true);
    assert.equal(cron.isReadAuthorized(cronRequest(`/api/files/model?k=${key}`)), true);
    for (const prefix of ['/api/img/photo', '/api/files/model', '/api/audio/art/song']) {
      assert.equal((await middleware(request(`${prefix}?k=${key}`))).status, 200);
      assert.equal((await middleware(request(`${prefix}?k=${key}`, 'HEAD'))).status, 200);
      assert.equal((await middleware(request(`${prefix}?k=${key}`, 'POST'))).status, 401);
    }
  }
  assert.equal(cron.isReadAuthorized(cronRequest('/file')), false);
  assert.equal(cron.isReadAuthorized(cronRequest('/file', 'password')), true);
  assert.equal((await middleware(request('/api/img/caption', 'POST', 'password'))).status, 200);
  assert.equal((await middleware(request('/api/caption/test-api', 'POST', 'password'))).status, 200);
  assert.equal((await middleware(request('/api/img/photo'))).status, 401);
  now += 2 * 12 * 60 * 60 * 1000;
  assert.equal(await edge.isValidReadKey(current), false);
  assert.equal(cron.isReadAuthorized(cronRequest(`/file?k=${current}`)), false);
  env.AI_TOOLKIT_DISABLE_READ_PROTECTION = 'true';
  assert.equal((await middleware(request('/api/img/photo'))).status, 200);
  assert.equal((await middleware(request('/api/img/caption', 'POST'))).status, 401);
  delete env.AI_TOOLKIT_DISABLE_READ_PROTECTION;
  env.AI_TOOLKIT_READ_SECRET = 'restarted-secret';
  assert.notEqual((await edge.getReadKeys())[0], current);
  delete env.AI_TOOLKIT_AUTH;
  assert.equal(cron.isReadAuthorized(cronRequest('/file')), true);
  assert.equal((await middleware(request('/api/img/photo'))).status, 200);
  const write = request('/api/img/caption', 'POST');
  write.headers.set('host', 'localhost:8675');
  write.headers.set('origin', 'https://other.example');
  assert.equal((await middleware(write)).status, 403);
  write.headers.set('origin', 'http://localhost:8675');
  assert.equal((await middleware(write)).status, 200);
  write.headers.set('sec-fetch-site', 'cross-site');
  assert.equal((await middleware(write)).status, 403);
  write.headers.set('sec-fetch-site', 'same-origin');
  assert.equal((await middleware(write)).status, 200);

  const writes = [], deletes = [];
  const datasets = path.resolve(root, 'datasets'), training = path.resolve(root, 'output');
  const imports = {
    'next/server': { NextResponse: Response },
    '@/server/settings': { getDatasetsRoot: async () => datasets, getTrainingFolder: async () => training },
    '@/helpers/groundedCaption': load('ui/src/helpers/groundedCaption.ts'),
    fs: { promises: {
      readFile: async () => { throw Object.assign(new Error('Not found'), { code: 'ENOENT' }); },
      access: async () => {}, writeFile: async (...args) => writes.push(args),
      unlink: async value => deletes.push(value),
    } },
  };
  const caption = load('ui/src/app/api/img/caption/route.ts', imports).POST;
  const remove = load('ui/src/app/api/img/delete/route.ts', imports).POST;
  const body = value => ({ json: async () => value });
  for (const imgPath of [null, path.join(datasets, '..', 'outside.png'), `${datasets}-other/photo.png`]) {
    assert.equal((await caption(body({ imgPath, caption: 'test' }))).status, 400);
    assert.equal((await remove(body({ imgPath }))).status, 400);
  }
  const image = path.join(datasets, 'album', 'photo.png');
  for (const ext of ['../../escape', '..\\escape']) {
    assert.equal((await caption(body({ imgPath: image, caption: 'test', ext }))).status, 400);
  }
  assert.equal(writes.length, 0);
  assert.equal(deletes.length, 0);
  for (const ext of ['txt', 'json']) {
    assert.equal((await caption(body({ imgPath: image, caption: 'caption', ext }))).status, 200);
    assert.equal(writes.at(-1)[0], image.replace(/\.png$/, `.${ext}`));
  }
  assert.equal((await remove(body({ imgPath: image }))).status, 200);
  assert.equal(deletes[0], image);
  assert.equal((await remove(body({ imgPath: path.join(training, 'job', 'sample.png') }))).status, 200);
  console.log('PASS: rolling key parity/expiry, media reads, authenticated and same-origin writes, caption/delete containment, txt/json captions');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
