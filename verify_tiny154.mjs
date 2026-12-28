#!/usr/bin/env node
// Verify the JavaScript port of the 154-byte classifier (tiny154.js)
// against the official MNIST test set.
//
// Usage:
//   node verify_tiny154.mjs [t10k-images-idx3-ubyte.gz] [t10k-labels-idx1-ubyte.gz]
//
// Defaults to ./data/t10k-*.gz. Download the IDX files from e.g.
// https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
// https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
//
// Expected: 9511/10000 = 95.11%, identical to the NumPy original
// (Python 3.12.3 / NumPy 1.26.4, program exec'd verbatim per image).
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const Tiny154 = require('./tiny154.js');

const imagesPath = process.argv[2] || 'data/t10k-images-idx3-ubyte.gz';
const labelsPath = process.argv[3] || 'data/t10k-labels-idx1-ubyte.gz';

function loadImages(path) {
    const raw = gunzipSync(readFileSync(path));
    const magic = raw.readUInt32BE(0);
    const n = raw.readUInt32BE(4);
    const rows = raw.readUInt32BE(8);
    const cols = raw.readUInt32BE(12);
    if (magic !== 2051 || rows !== 28 || cols !== 28) {
        throw new Error(`unexpected image file header: magic=${magic} ${rows}x${cols}`);
    }
    return { n, pixels: raw.subarray(16) };
}

function loadLabels(path) {
    const raw = gunzipSync(readFileSync(path));
    const magic = raw.readUInt32BE(0);
    const n = raw.readUInt32BE(4);
    if (magic !== 2049) throw new Error(`unexpected label file header: magic=${magic}`);
    return { n, labels: raw.subarray(8) };
}

const { n, pixels } = loadImages(imagesPath);
const { labels } = loadLabels(labelsPath);
if (labels.length !== n) throw new Error(`image/label count mismatch: ${n} vs ${labels.length}`);

const perClass = Array.from({ length: 10 }, () => ({ correct: 0, total: 0 }));
let correct = 0;
const t0 = performance.now();
for (let i = 0; i < n; i++) {
    const x = pixels.subarray(i * 784, (i + 1) * 784); // raw uint8 ink, 0..255
    const { prediction } = Tiny154.predict(x);
    perClass[labels[i]].total++;
    if (prediction === labels[i]) {
        correct++;
        perClass[labels[i]].correct++;
    }
}
const seconds = (performance.now() - t0) / 1000;

console.log(`program bytes: ${Buffer.byteLength(Tiny154.PROGRAM)}`);
console.log(`test accuracy: ${correct}/${n} = ${(100 * correct / n).toFixed(2)}%`);
console.log(`per-class: ${perClass.map((c, d) => `${d}:${(100 * c.correct / c.total).toFixed(1)}%`).join(' ')}`);
console.log(`time: ${seconds.toFixed(2)}s (${(1000 * seconds / n).toFixed(2)} ms/image)`);

if (n === 10000 && correct !== 9511) {
    console.error(`MISMATCH: expected 9511 correct, got ${correct}`);
    process.exit(1);
}
