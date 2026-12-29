// CPython-compatible MT19937 random generator.
//
// This is a faithful port of the CPython `random` module (C implementation,
// Modules/_randommodule.c) so that a seed produces *exactly* the same sequence
// of numbers in the browser as it does in the Python reference implementation.
// Every random stream in the AIAL project is seeded with a string such as
// "layout:7:4x4" or "spawn:42", so reproducing Python's RNG bit-for-bit lets
// the web app generate the same buildings, dirt and exploration draws as the
// documented results.
//
// Seed conversion mirrors CPython's random.seed:
//   int seed        -> 32-bit chunks from the right (little-endian), unsigned
//   string seed     -> int.from_bytes(utf8 + sha512(utf8).digest(), 'big')
//                      then the same chunking
//   float seed      -> int(seed) (not used by AIAL; supported for completeness)

import { sha512 } from "./sha512.js";

const N = 624;
const M = 397;
const MATRIX_A = 0x9908b0df;
const UPPER_MASK = 0x80000000;
const LOWER_MASK = 0x7fffffff;

/** Convert a seed (number, BigInt, string or Uint8Array) to little-endian 32-bit chunks. */
function keyChunks(seed) {
  if (typeof seed === "bigint") {
    let v = seed < 0n ? -seed : seed;
    const chunks = [];
    if (v === 0n) chunks.push(0);
    while (v > 0n) {
      chunks.push(Number(v & 0xffffffffn));
      v >>= 32n;
    }
    return chunks;
  }
  if (typeof seed === "string") {
    const bytes = new TextEncoder().encode(seed);
    const digest = sha512(bytes);
    const all = new Uint8Array(bytes.length + digest.length);
    all.set(bytes, 0);
    all.set(digest, bytes.length);
    let v = 0n;
    for (const b of all) v = (v << 8n) | BigInt(b);
    return keyChunks(v);
  }
  if (seed instanceof Uint8Array) {
    let v = 0n;
    for (const b of seed) v = (v << 8n) | BigInt(b);
    return keyChunks(v);
  }
  // number or anything number-like: CPython uses int(seed) (abs of it)
  return keyChunks(BigInt(Math.trunc(Number(seed))));
}

/** A CPython-equivalent random.Random instance. */
export class CRandom {
  constructor(seed) {
    this._mt = new Uint32Array(N);
    this._initByArray(keyChunks(seed));
    this._idx = N;
  }

  _initByArray(key) {
    const mt = this._mt;
    // init_genrand(19650218)
    mt[0] = 19650218;
    for (let i = 1; i < N; i++) {
      mt[i] = (Math.imul(1812433253, (mt[i - 1] ^ (mt[i - 1] >>> 30)) >>> 0) + i) >>> 0;
    }
    let i = 1;
    let j = 0;
    for (let kk = N > key.length ? N : key.length; kk; kk--) {
      const a = (mt[i - 1] ^ (mt[i - 1] >>> 30)) >>> 0;
      mt[i] = ((mt[i] ^ Math.imul(a, 1664525)) + (key[j] >>> 0) + j) >>> 0;
      i++;
      j++;
      if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
      if (j >= key.length) j = 0;
    }
    for (let kk = N - 1; kk; kk--) {
      const a = (mt[i - 1] ^ (mt[i - 1] >>> 30)) >>> 0;
      mt[i] = ((mt[i] ^ Math.imul(a, 1566083941)) - i) >>> 0;
      i++;
      if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
    }
    mt[0] = 0x80000000;
  }

  /** genrand_uint32: one tempered 32-bit word. */
  _uint32() {
    const mt = this._mt;
    if (this._idx >= N) {
      for (let k = 0; k < N - M; k++) {
        const y = (mt[k] & UPPER_MASK) | (mt[k + 1] & LOWER_MASK);
        mt[k] = (mt[k + M] ^ (y >>> 1) ^ ((y & 1) ? MATRIX_A : 0)) >>> 0;
      }
      for (let k = N - M; k < N - 1; k++) {
        const y = (mt[k] & UPPER_MASK) | (mt[(k + 1) % N] & LOWER_MASK);
        mt[k] = (mt[k + M - N] ^ (y >>> 1) ^ ((y & 1) ? MATRIX_A : 0)) >>> 0;
      }
      const y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
      mt[N - 1] = (mt[M - 1] ^ (y >>> 1) ^ ((y & 1) ? MATRIX_A : 0)) >>> 0;
      this._idx = 0;
    }
    let y = mt[this._idx++];
    y ^= y >>> 11;
    y ^= ((y << 7) & 0x9d2c5680) >>> 0;
    y ^= ((y << 15) & 0xefc60000) >>> 0;
    y ^= y >>> 18;
    return y >>> 0;
  }

  /** random.random(): one float in [0, 1). */
  random() {
    const a = this._uint32() >>> 5;
    const b = this._uint32() >>> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
  }

  /** random.getrandbits(k): an int with k random bits (C fast path for k <= 32). */
  getrandbits(k) {
    if (k < 0) throw new Error("number of bits must be non-negative");
    if (k === 0) return 0n;
    if (k <= 32) return BigInt(this._uint32() >>> (32 - k));
    // Multi-word: words filled least-significant first, last word trimmed.
    const words = Math.floor((k - 1) / 32) + 1;
    let value = 0n;
    let remaining = k;
    for (let i = 0; i < words; i++) {
      let r = this._uint32();
      if (remaining < 32) r >>>= 32 - remaining;
      value |= BigInt(r) << BigInt(32 * i);
      remaining -= 32;
    }
    return value;
  }

  /** random._randbelow(n): a random int in [0, n) for n > 0. */
  randbelow(n) {
    if (n <= 0) throw new Error("randbelow expects a positive range");
    const k = BigInt(n).toString(2).length; // n.bit_length()
    let r = this.getrandbits(k);
    while (r >= n) r = this.getrandbits(k);
    return Number(r);
  }

  /** random.randrange(start, stop) with integer bounds and step 1. */
  randrange(start, stop) {
    const width = stop - start;
    if (width <= 0) throw new Error("empty range for randrange");
    return start + this.randbelow(width);
  }

  /** random.randint(a, b): inclusive integer. */
  randint(a, b) {
    return this.randrange(a, b + 1);
  }

  /** random.choice(seq): one element of a non-empty array. */
  choice(seq) {
    if (seq.length === 0) throw new Error("Cannot choose from an empty sequence");
    return seq[this.randbelow(seq.length)];
  }

  /** random.sample(population, k): k distinct elements (CPython algorithm). */
  sample(population, k) {
    const n = population.length;
    if (k < 0 || k > n) throw new Error("Sample larger than population or is negative");
    const result = new Array(k);
    let setsize = 21; // size of a small set minus size of an empty list
    if (k > 5) setsize += 4 ** Math.ceil(Math.log(k * 3) / Math.log(4));
    if (n <= setsize) {
      // Invariant: non-selected at pool[0 : n-i]
      const pool = population.slice();
      for (let i = 0; i < k; i++) {
        const j = this.randbelow(n - i);
        result[i] = pool[j];
        pool[j] = pool[n - i - 1]; // move non-selected item into vacancy
      }
    } else {
      const selected = new Set();
      for (let i = 0; i < k; i++) {
        let j = this.randbelow(n);
        while (selected.has(j)) j = this.randbelow(n);
        selected.add(j);
        result[i] = population[j];
      }
    }
    return result;
  }
}

/** Create a CPython-compatible random generator for the given seed. */
export function rng(seed) {
  return new CRandom(seed);
}
