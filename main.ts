// Independently implemented PNG recompressor. All search budgets are fixed.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync } from 'node:zlib';

// Build reflected CRC remainders without a bundled lookup table.
const crcTable = new Uint32Array(256);
for (let i = 0; i !== 256; ++i) {
  let remainder = i;
  for (let bit = 8; bit; --bit) {
    const low = remainder & 1;
    remainder >>>= 1;
    if (low) remainder ^= 0xedb88320;
  }
  crcTable[i] = remainder;
}
function chunk(name, payload) {
  const packet = Buffer.alloc(payload.length + 12);
  packet.writeUInt32BE(payload.length, 0);
  packet.write(name, 4, 4, 'ascii');
  payload.copy(packet, 8);
  let checksum = 0xffffffff;
  for (const byte of packet.subarray(4, packet.length - 4)) {
    checksum = (checksum >>> 8) ^ crcTable[(checksum ^ byte) & 255];
  }
  packet.writeUInt32BE((checksum ^ 0xffffffff) >>> 0, packet.length - 4);
  return packet;
}
function predictor(left, up, corner) {
  const dl = Math.abs(up - corner);
  const du = Math.abs(left - corner);
  const dc = Math.abs(left + up - 2 * corner);
  return dl <= du && dl <= dc ? left : du <= dc ? up : corner;
}
function readStored(file) {
  const image = readFileSync(file);
  const w = image.readUInt32BE(16), h = image.readUInt32BE(20);
  if (image[24] !== 8 || image[25] !== 6 || image[28] !== 0) throw Error('Expected 8-bit noninterlaced RGBA input');
  const pieces = [];
  for (let at = 8; at < image.length;) {
    const length = image.readUInt32BE(at);
    if (image.toString('ascii', at + 4, at + 8) === 'IDAT') pieces.push(image.subarray(at + 8, at + 8 + length));
    at += length + 12;
  }
  const stride = w * 4;
  const inflated = inflateSync(Buffer.concat(pieces), { maxOutputLength: (stride + 1) * h });
  if (inflated.length !== (stride + 1) * h) throw Error('Wrong scanline length');
  const pixels = Buffer.alloc(stride * h);
  for (let y = 0; y < h; ++y) {
    const from = y * (stride + 1), base = y * stride;
    const filter = inflated[from];
    if (filter > 4) throw Error('Unknown filter');
    for (let x = 0; x < stride; ++x) {
      const l = x < 4 ? 0 : pixels[base + x - 4];
      const u = y ? pixels[base + x - stride] : 0;
      const c = y && x >= 4 ? pixels[base + x - stride - 4] : 0;
      const prediction = filter === 0 ? 0 : filter === 1 ? l : filter === 2 ? u : filter === 3 ? (l + u) >>> 1 : predictor(l, u, c);
      pixels[base + x] = inflated[from + 1 + x] + prediction;
    }
  }
  return { w, h, pixels };
}
function representations(pixels) {
  let grey = true, opaque = true, palettePossible = true;
  const colours = new Map();
  for (let at = 0; at < pixels.length; at += 4) {
    grey = grey && pixels[at] === pixels[at + 1] && pixels[at] === pixels[at + 2];
    opaque = opaque && pixels[at + 3] === 255;
    if (palettePossible) {
      const key = pixels.readUInt32BE(at);
      if (!colours.has(key)) colours.set(key, colours.size);
      if (colours.size > 256) palettePossible = false;
    }
  }
  const variants = [{ type: 6, channels: 4, samples: pixels, extras: [] }];
  if (opaque || grey) {
    const channels = grey ? (opaque ? 1 : 2) : 3;
    const samples = Buffer.alloc(pixels.length / 4 * channels);
    for (let src = 0, dst = 0; src < pixels.length; src += 4) {
      samples[dst++] = pixels[src];
      if (!grey) { samples[dst++] = pixels[src + 1]; samples[dst++] = pixels[src + 2]; }
      if (grey && !opaque) samples[dst++] = pixels[src + 3];
    }
    variants.push({ type: grey ? (opaque ? 0 : 4) : 2, channels, samples, extras: [] });
  }
  if (palettePossible) {
    const rgb = Buffer.alloc(colours.size * 3), alpha = Buffer.alloc(colours.size);
    let lastAlpha = -1;
    for (const [key, index] of colours) {
      rgb[index * 3] = key >>> 24;
      rgb[index * 3 + 1] = key >>> 16;
      rgb[index * 3 + 2] = key >>> 8;
      alpha[index] = key & 255;
      if (alpha[index] !== 255) lastAlpha = index;
    }
    const samples = Buffer.alloc(pixels.length / 4);
    for (let at = 0; at < samples.length; ++at) samples[at] = colours.get(pixels.readUInt32BE(at * 4));
    const extras = [chunk('PLTE', rgb)];
    if (lastAlpha >= 0) extras.push(chunk('tRNS', alpha.subarray(0, lastAlpha + 1)));
    variants.push({ type: 3, channels: 1, samples, extras });
  }
  return variants;
}
// Cache all five residual streams; adaptive selection does not repeat predictors.
function filterCandidates(samples, w, h, channels) {
  const stride = w * channels, rowSize = stride + 1;
  const fixed = Array.from({ length: 5 }, () => Buffer.alloc(rowSize * h));
  const adaptive = Buffer.alloc(rowSize * h);
  for (let y = 0; y < h; ++y) {
    const row = y * rowSize, base = y * stride;
    const costs = [0, 0, 0, 0, 0];
    for (let t = 0; t < 5; ++t) fixed[t][row] = t;
    for (let x = 0; x < stride; ++x) {
      const v = samples[base + x];
      const l = x >= channels ? samples[base + x - channels] : 0;
      const u = y > 0 ? samples[base + x - stride] : 0;
      const c = y > 0 && x >= channels ? samples[base + x - stride - channels] : 0;
      const predictions = [0, l, u, (l + u) >>> 1, predictor(l, u, c)];
      for (let t = 0; t < 5; ++t) {
        const residual = (v - predictions[t]) & 255;
        fixed[t][row + x + 1] = residual;
        costs[t] += Math.min(residual, 256 - residual);
      }
    }
    let chosen = 0;
    for (let t = 1; t < 5; ++t) if (costs[t] < costs[chosen]) chosen = t;
    fixed[chosen].copy(adaptive, row, row, row + rowSize);
  }
  return [...fixed, adaptive];
}
function encode(image) {
  let winner = null;
  const variants = representations(image.pixels);
  for (const variant of variants) {
    const header = Buffer.alloc(13);
    header.writeUInt32BE(image.w, 0); header.writeUInt32BE(image.h, 4);
    header[8] = 8; header[9] = variant.type;
    const prefix = [Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header), ...variant.extras];
    const streams = filterCandidates(variant.samples, image.w, image.h, variant.channels);
    // RGBA Paeth remains a safety candidate when reduction is available;
    // spend the wider filter search on the reduced representation instead.
    const reduced = variant.type === 6 && variants.length > 1;
    const trials = [];
    const consider = (packed) => {
      const png = Buffer.concat([...prefix, chunk('IDAT', packed), chunk('IEND', Buffer.alloc(0))]);
      if (winner === null || png.length < winner.length) winner = png;
    };
    for (let index = 0; index < streams.length; ++index) {
      if (reduced && index !== 4) continue;
      const packed = deflateSync(streams[index], { level: 9, memLevel: 8, strategy: 0 });
      trials.push({ index, size: packed.length });
      consider(packed);
    }
    trials.sort((a, b) => a.size - b.size || a.index - b.index);
    // A fixed two-stream shortlist, ranked only by measured compressed bytes.
    for (const trial of trials.slice(0, 2)) {
      for (const strategy of [0, 1]) {
        consider(deflateSync(streams[trial.index], { level: 9, memLevel: 9, strategy }));
      }
    }
  }
  return winner;
}
const inputRoot = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputRoot = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(inputRoot).sort()) {
  const result = encode(readStored(join(inputRoot, id, 'image.png')));
  if (result.length > 4194304) throw Error('Output exceeds limit');
  mkdirSync(join(outputRoot, id), { recursive: true });
  writeFileSync(join(outputRoot, id, 'image.png'), result);
}
