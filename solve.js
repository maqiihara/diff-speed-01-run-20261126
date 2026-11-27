// Fast drop-in for makefun-diff 1.0.0 (make.fun's own line diff).
// Same answers, faster: lines are interned to integer ids once per case, and
// Myers's greedy search runs on typed V arrays with a backtrack instead of
// jsdiff's per-step path objects, so the search allocates almost nothing.
// The recurrence, the deletion-preferred tie-break, the edge guards and the
// first-path-to-the-end rule are makefun-diff's own, step for step.

/** The patch's first word. */
export const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
export const CONTEXT = 3;

/** The op of a kept, a deleted and an inserted line, as the patch writes them. */
const KEEP = '=';
const DELETE = '-';
const INSERT = '+';

/** Bit marking a line id that ends its text with no newline. */
const NO_NL = 0x40000000;

/**
 * A text's lines as integer ids. Lines are cut after every '\n'; the last line
 * with no '\n' is a line too. Two lines share an id exactly when they are the
 * same code units, newline or its absence included: ids come from one map for
 * lines with a newline and one (flagged) map for the single last line without.
 * `parts` is the text split on '\n', `n` its line count, `endsNL` whether it
 * ends with a newline. The maps are shared by both texts of one case.
 */
function intern(parts, n, endsNL, mapNL, mapNoNL) {
  const ids = new Int32Array(n);
  const last = n - 1;
  for (let i = 0; i < n; i++) {
    const p = parts[i];
    if (i === last && !endsNL) {
      let id = mapNoNL.get(p);
      if (id === undefined) {
        id = mapNoNL.size;
        mapNoNL.set(p, id);
      }
      ids[i] = NO_NL | id;
    } else {
      let id = mapNL.get(p);
      if (id === undefined) {
        id = mapNL.size;
        mapNL.set(p, id);
      }
      ids[i] = id;
    }
  }
  return ids;
}

/** Push a run, merging with the previous one when it is the same kind. */
function pushRun(runs, kind, count) {
  const last = runs[runs.length - 1];
  if (last !== undefined && last.kind === kind) last.count += count;
  else runs.push({ kind, count });
}

/**
 * Walk the stored V arrays back from (dEnd, kEnd) to the start, rebuilding the
 * edit script's runs in order. At each step the move is re-decided with the
 * forward pass's own rule (deletion when it reaches at least as far into the
 * old text), so the path is the same one the forward pass took.
 */
function backtrack(Vs, dEnd, kEnd, n, m) {
  const rev = [];
  let d = dEnd;
  let k = kEnd;
  let x = Vs[dEnd][kEnd + dEnd] - 1;
  while (d > 0) {
    const prev = Vs[d - 1];
    const plen = prev.length;
    const iDel = k + d - 2;
    const iIns = k + d;
    const sDel = iDel >= 0 && iDel < plen ? prev[iDel] : 0;
    const sIns = iIns >= 0 && iIns < plen ? prev[iIns] : 0;
    const canDel = sDel !== 0 && sDel <= n;
    const canIns = sIns !== 0 && sIns - k - 2 < m;
    let moveX;
    let prevK;
    let prevX;
    let kind;
    if (canDel && (!canIns || sDel >= sIns - 1)) {
      // Deletion: consumed old line sDel - 1, from diagonal k - 1.
      kind = DELETE;
      prevK = k - 1;
      prevX = sDel - 1;
      moveX = sDel;
    } else {
      // Insertion: consumed new line sIns - k - 2, from diagonal k + 1.
      kind = INSERT;
      prevK = k + 1;
      prevX = sIns - 1;
      moveX = sIns - 1;
    }
    const snake = x - moveX;
    if (snake > 0) pushRun(rev, KEEP, snake);
    pushRun(rev, kind, 1);
    x = prevX;
    d--;
    k = prevK;
  }
  if (x > 0) pushRun(rev, KEEP, x);
  rev.reverse();
  return rev;
}

/**
 * The runs of the edit script of A[a0..a1) into B[b0..b1): [{ kind, count }],
 * in order. V[d][k + d] holds the old lines consumed on diagonal k at depth d
 * plus one (0 means no path): the forward pass's furthest point, the snake
 * included. The guards keep every move inside both texts, and the deletion
 * wins when both candidates reach the same point.
 */
function editRuns(A, B, a0, a1, b0, b1) {
  const n = a1 - a0;
  const m = b1 - b0;
  const Am = A.subarray(a0, a1);
  const Bm = B.subarray(b0, b1);
  const Vs = [];
  let x = 0;
  let y = 0;
  while (x < n && y < m && Am[x] === Bm[y]) {
    x++;
    y++;
  }
  const v0 = new Int32Array(1);
  v0[0] = x + 1;
  Vs.push(v0);
  if (x >= n && y >= m) return [];
  for (let d = 1; d <= n + m; d++) {
    const v = new Int32Array(2 * d + 1);
    const prev = Vs[d - 1];
    const plen = prev.length;
    Vs.push(v);
    // Edge k = -d: insertion only, from diagonal -d + 1 (prev index 0).
    {
      const sIns = prev[0];
      if (sIns !== 0 && sIns + d - 2 < m) {
        let xx = sIns - 1;
        let yy = xx + d;
        while (xx < n && yy < m && Am[xx] === Bm[yy]) {
          xx++;
          yy++;
        }
        v[0] = xx + 1;
        if (xx >= n && yy >= m) return backtrack(Vs, d, -d, n, m);
      }
    }
    // Interior k = -d + 2 .. d - 2: both predecessors in range.
    for (let idx = 2; idx <= 2 * d - 2; idx += 2) {
      const k = idx - d;
      const sDel = prev[idx - 2];
      const sIns = prev[idx];
      const canDel = sDel !== 0 && sDel <= n;
      const canIns = sIns !== 0 && sIns - k - 2 < m;
      if (!canDel && !canIns) continue;
      let xx = canDel && (!canIns || sDel >= sIns - 1) ? sDel : sIns - 1;
      let yy = xx - k;
      while (xx < n && yy < m && Am[xx] === Bm[yy]) {
        xx++;
        yy++;
      }
      v[idx] = xx + 1;
      if (xx >= n && yy >= m) return backtrack(Vs, d, k, n, m);
    }
    // Edge k = d: deletion only, from diagonal d - 1 (prev index plen - 1).
    {
      const sDel = prev[plen - 1];
      if (sDel !== 0 && sDel <= n) {
        let xx = sDel;
        let yy = xx - d;
        while (xx < n && yy < m && Am[xx] === Bm[yy]) {
          xx++;
          yy++;
        }
        v[2 * d] = xx + 1;
        if (xx >= n && yy >= m) return backtrack(Vs, d, d, n, m);
      }
    }
  }
  throw new Error('makefun-diff: the search ended without reaching both ends');
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, part, noNL) {
  return noNL ? `${op}${part}\n%\n` : `${op}${part}\n`;
}

/** make.fun's own patch of input.old into input.new (the header). */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const mapNL = new Map();
  const mapNoNL = new Map();
  const oldParts = input.old.split('\n');
  const newParts = input.new.split('\n');
  const oldEndsNL = oldParts[oldParts.length - 1] === '';
  const newEndsNL = newParts[newParts.length - 1] === '';
  const n = oldEndsNL ? oldParts.length - 1 : oldParts.length;
  const m = newEndsNL ? newParts.length - 1 : newParts.length;
  const A = intern(oldParts, n, oldEndsNL, mapNL, mapNoNL);
  const B = intern(newParts, m, newEndsNL, mapNL, mapNoNL);

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...editRuns(A, B, prefix, n - suffix, prefix, m - suffix));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written(KEEP, oldParts[at], at === n - 1 && !oldEndsNL));
      for (let i = 0; i < c.dels; i++) out.push(written(DELETE, oldParts[c.o + i], c.o + i === n - 1 && !oldEndsNL));
      for (let i = 0; i < c.ins; i++) out.push(written(INSERT, newParts[c.p + i], c.p + i === m - 1 && !newEndsNL));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written(KEEP, oldParts[at], at === n - 1 && !oldEndsNL));
  }
  return out.join('');
}
