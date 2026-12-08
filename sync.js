/* DuoKeys song sync: lines every melody note up with where it is actually sung in a recording. No DOM. */
const DKSync = (() => {
  'use strict';
  const SR = 8000, HOP = 160, WIN = 512;           // 20 ms frames, 64 ms window
  const HOP_S = HOP / SR;
  const yieldNow = () => new Promise(r => setTimeout(r, 0));

  /** Mono samples at any rate -> 8 kHz (box filter, enough for melody pitch). */
  function downsample(data, rate) {
    if (rate === SR) return Float32Array.from(data);
    const f = rate / SR, n = Math.floor(data.length / f), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.floor(i * f), b = Math.min(data.length, Math.floor((i + 1) * f));
      let s = 0;
      for (let k = a; k < b; k++) s += data[k];
      out[i] = s / Math.max(1, b - a);
    }
    return out;
  }

  /** YIN pitch track. -> { midi (float, -1 = none), conf 0..1, onset 0..1, hop } */
  async function pitchTrack(x, onProgress) {
    const n = Math.max(0, Math.floor((x.length - WIN) / HOP));
    const midi = new Float32Array(n).fill(-1), conf = new Float32Array(n), rms = new Float32Array(n);
    const tauMin = Math.floor(SR / 900), tauMax = Math.ceil(SR / 110), W = WIN - tauMax;
    const d = new Float32Array(tauMax + 2), cm = new Float32Array(tauMax + 2);
    for (let f = 0; f < n; f++) {
      const o = f * HOP;
      let e = 0;
      for (let k = 0; k < WIN; k++) e += x[o + k] * x[o + k];
      rms[f] = Math.sqrt(e / WIN);
      if (rms[f] < 1e-4) continue;
      for (let tau = 1; tau <= tauMax; tau++) {
        let s = 0;
        for (let k = 0; k < W; k++) { const v = x[o + k] - x[o + k + tau]; s += v * v; }
        d[tau] = s;
      }
      let run = 0;
      cm[0] = 1;
      for (let tau = 1; tau <= tauMax; tau++) { run += d[tau]; cm[tau] = run > 0 ? d[tau] * tau / run : 1; }
      let tau = -1;
      for (let t = tauMin; t < tauMax; t++) {
        if (cm[t] < 0.2) { while (t + 1 < tauMax && cm[t + 1] < cm[t]) t++; tau = t; break; }
      }
      if (tau < 0) {
        let best = tauMin;
        for (let t = tauMin; t < tauMax; t++) if (cm[t] < cm[best]) best = t;
        if (cm[best] < 0.4) tau = best;
      }
      if (tau > 0) {
        const a = cm[tau - 1], b = cm[tau], c = cm[tau + 1];
        const den = a - 2 * b + c;
        const t = den !== 0 ? tau + 0.5 * (a - c) / den : tau;
        midi[f] = 69 + 12 * Math.log2(SR / t / 440);
        conf[f] = Math.max(0, Math.min(1, 1 - cm[tau]));
      }
      if (f % 400 === 0) { if (onProgress) onProgress(f / n); await yieldNow(); }
    }
    // Quiet frames carry no melody.
    const sorted = Array.from(rms).sort((a, b) => a - b);
    const floor = Math.max(0.002, (sorted[Math.floor(sorted.length * 0.15)] || 0) * 1.6);
    // Onsets from short-window loudness (20 ms), centred like the pitch window, so syllable dips show.
    const e20 = new Float32Array(n);
    for (let f = 0; f < n; f++) {
      const c = f * HOP + (WIN >> 1) - (HOP >> 1);
      let e = 0;
      for (let k = 0; k < HOP; k++) { const v = x[c + k] || 0; e += v * v; }
      e20[f] = Math.sqrt(e / HOP);
    }
    const onset = new Float32Array(n);
    let peak = 1e-9;
    for (let f = 0; f < n; f++) {
      if (rms[f] < floor) { midi[f] = -1; conf[f] = 0; }
      const prev = f > 1 ? Math.min(e20[f - 1], e20[f - 2]) : (f ? e20[f - 1] : e20[f]);
      onset[f] = Math.max(0, e20[f] - prev);
    }
    const os = Array.from(onset).sort((a, b) => a - b);
    peak = os[Math.floor(os.length * 0.97)] || 1e-9;
    for (let f = 0; f < n; f++) onset[f] = Math.min(1, onset[f] / peak);
    // A pitch change marks a new note too (legato singing has no loudness bump).
    const change = new Uint8Array(n);
    for (let f = 1; f < n; f++) if (midi[f] > 0 && (midi[f - 1] < 0 || Math.abs(midi[f] - midi[f - 1]) > 0.7)) change[f] = 1;
    if (onProgress) onProgress(1);
    return { midi, conf, onset, change, hop: HOP_S, offset: WIN / 2 / SR };
  }

  /** Beat length (seconds) from the clip's onset pattern, with a confidence 0..1. */
  function estimateBeat(track) {
    const o = track.onset, n = o.length, hop = track.hop;
    if (n < 400) return null;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += o[i];
    mean /= n;
    const x = new Float32Array(n);
    for (let i = 0; i < n; i++) x[i] = o[i] - mean;
    let zero = 0;
    for (let i = 0; i < n; i++) zero += x[i] * x[i];
    if (zero <= 0) return null;
    const lo = Math.floor(0.33 / hop), hi = Math.ceil(1.0 / hop);
    const ac = new Float32Array(hi + 2);
    for (let L = lo - 1; L <= hi + 1; L++) {
      let s = 0;
      for (let i = 0; i + L < n; i++) s += x[i] * x[i + L];
      ac[L] = s / zero;
    }
    let best = lo, bestScore = -Infinity;
    for (let L = lo; L <= hi; L++) {
      const prior = Math.exp(-0.5 * Math.pow(Math.log2(L * hop / 0.5) / 0.6, 2));   // favour ~120 BPM, avoids half/double mistakes
      const score = ac[L] * (0.6 + 0.4 * prior);
      if (score > bestScore) { bestScore = score; best = L; }
    }
    const a = ac[best - 1], b = ac[best], c = ac[best + 1], den = a - 2 * b + c;
    const L = den !== 0 ? best + 0.5 * (a - c) / den : best;
    return { beat: L * hop, conf: Math.max(0, Math.min(1, b)) };
  }

  const pcOf = m => ((Math.round(m) % 12) + 12) % 12;
  const circ = (a, b) => { const x = (((a - b) % 12) + 12) % 12; return Math.min(x, 12 - x); };

  /** Where in the recording the song starts, and the key difference. Audio time = song time + shift. */
  function coarseAlign(mel, track, maxShift = 40) {
    const step = 0.1, k = Math.round(step / track.hop);
    const nb = Math.floor(track.midi.length / k);
    const det = new Int8Array(nb).fill(-1);
    for (let b = 0; b < nb; b++) {
      const h = new Float32Array(12);
      for (let f = b * k; f < (b + 1) * k; f++) if (track.midi[f] > 0 && track.conf[f] > 0.55) h[pcOf(track.midi[f])] += track.conf[f];
      let best = -1, bv = 0;
      for (let p = 0; p < 12; p++) if (h[p] > bv) { bv = h[p]; best = p; }
      det[b] = best;
    }
    const end = Math.max(...mel.map(e => e.time + e.dur));
    const ne = Math.ceil(end / step);
    const exp = new Int8Array(ne).fill(-1);
    for (const e of mel) for (let b = Math.floor(e.time / step); b < Math.min(ne, Math.ceil((e.time + e.dur) / step)); b++) exp[b] = e.pitch % 12;
    let best = { score: -1, shift: 0, tr: 0 };
    const S = Math.round(maxShift / step);
    for (let s = -S; s <= Math.round(20 / step); s++) {
      const h = new Int32Array(12);
      let both = 0;
      for (let b = 0; b < ne; b++) {
        const a = b + s;
        if (a < 0 || a >= nb || exp[b] < 0 || det[a] < 0) continue;
        h[(((det[a] - exp[b]) % 12) + 12) % 12]++;
        both++;
      }
      let tr = 0;
      for (let p = 1; p < 12; p++) if (h[p] > h[tr]) tr = p;
      if (h[tr] > best.score) best = { score: h[tr], shift: s * step, tr, both };
    }
    return { shift: best.shift, transpose: best.tr, agreement: best.both ? best.score / best.both : 0, overlap: best.both || 0 };
  }

  /** Banded DTW: each note gets a run of frames near where we expect it. -> start frame per note + per-note fit. */
  function dtwAlign(mel, track, shift, tr, band = 2.5) {
    const n = mel.length, F = track.midi.length, B = Math.round(band / track.hop);
    const lo = new Int32Array(n), hi = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const c = Math.round((mel[i].time + shift) / track.hop);
      lo[i] = Math.max(0, c - B);
      hi[i] = Math.min(F - 1, c + B);
      if (i && lo[i] < lo[i - 1]) lo[i] = lo[i - 1];
      if (hi[i] < lo[i]) hi[i] = lo[i];
    }
    const cost = (i, j) => {
      const m = track.midi[j], cf = track.conf[j];
      const prior = 0.04 * Math.abs(j - (mel[i].time + shift) / track.hop) / B;
      if (m < 0 || cf < 0.4) return 0.55 + prior;
      return Math.min(1, circ(m, mel[i].pitch + tr) / 2.5) * cf + (1 - cf) * 0.45 + prior;
    };
    const dp = [], bp = [];
    for (let i = 0; i < n; i++) {
      const w = hi[i] - lo[i] + 1;
      const row = new Float32Array(w).fill(Infinity), back = new Uint8Array(w);
      for (let jj = 0; jj < w; jj++) {
        const j = lo[i] + jj;
        let stay = jj > 0 ? row[jj - 1] : Infinity;
        let start = Infinity;
        if (i === 0) start = 0;
        else {
          const pj = j - 1 - lo[i - 1];
          if (pj >= 0 && pj < dp[i - 1].length) start = dp[i - 1][pj];
        }
        start -= 0.35 * track.onset[j];
        if (track.change && track.change[j] && circ(track.midi[j], mel[i].pitch + tr) < 0.8) start -= 0.25;
        if (track.midi[j] < 0 || track.conf[j] < 0.4) start += 0.3;   // notes begin where something is sung
        const c = cost(i, j) - 0.5;
        if (start < stay) { row[jj] = start + c; back[jj] = 1; }
        else { row[jj] = stay + c; back[jj] = 0; }
      }
      dp.push(row); bp.push(back);
    }
    // Best end for the last note, then walk back.
    const last = dp[n - 1];
    let jj = 0;
    for (let k = 1; k < last.length; k++) if (last[k] < last[jj]) jj = k;
    if (!Number.isFinite(last[jj])) return null;
    const total = last[jj];
    const startF = new Int32Array(n), fit = new Float32Array(n);
    let i = n - 1, j = lo[i] + jj, frames = 0, sum = 0;
    while (i >= 0) {
      const k = j - lo[i];
      sum += cost(i, j); frames++;
      if (bp[i][k] === 1) {
        startF[i] = j; fit[i] = sum / frames; sum = 0; frames = 0;
        i--; j--;
      } else j--;
      if (j < 0 && i >= 0) { for (; i >= 0; i--) { startF[i] = 0; fit[i] = 1; } break; }
    }
    // Clean-up 1: a note starts where singing starts, not in the silence before it.
    const endF = lo[n - 1] + jj + 1;
    const voiced = f => track.midi[f] > 0 && track.conf[f] >= 0.4;
    for (let k = 0; k < n; k++) {
      const end = k + 1 < n ? startF[k + 1] : endF;
      let f = startF[k];
      while (f < end - 1 && !voiced(f)) f++;
      startF[k] = f;
    }
    // Clean-up 2: in a run of the same pitch, put the boundaries on the real syllable onsets.
    for (let a = 0; a < n;) {
      let b = a;
      while (b + 1 < n && circ(mel[b + 1].pitch, mel[a].pitch) === 0) b++;
      if (b > a) {
        const from = startF[a], to = b + 1 < n ? startF[b + 1] : endF, need = b - a;
        const peaks = [];
        for (let f = from + 3; f < to - 2; f++) {
          if (track.onset[f] > 0.3 && track.onset[f] >= track.onset[f - 1] && track.onset[f] >= track.onset[f + 1]) peaks.push(f);
        }
        peaks.sort((x, y) => track.onset[y] - track.onset[x]);
        const chosen = [];
        for (const f of peaks) if (chosen.every(c => Math.abs(c - f) >= 3)) { chosen.push(f); if (chosen.length === need) break; }
        if (chosen.length === need) {
          chosen.sort((x, y) => x - y);
          for (let k = 0; k < need; k++) startF[a + 1 + k] = chosen[k];
        } else {
          // No clear onsets: split by the notes' written lengths.
          const w = [];
          for (let k = a; k <= b; k++) w.push(mel[k].dur);
          const tot = w.reduce((x, y) => x + y, 0);
          let acc = 0;
          for (let k = a + 1; k <= b; k++) { acc += w[k - 1 - a]; startF[k] = Math.round(from + (to - from) * acc / tot); }
        }
      }
      a = b + 1;
    }
    const mean = fit.reduce((a, b) => a + b, 0) / n;
    return { startF, fit, mean, total };
  }

  /**
   * Sync from a short clip of the real song (e.g. Apple's 30 s preview). Learns the real rhythm of every
   * notes line heard in the clip and applies it to every repeat of that line in the song.
   * -> { arrangement, report } or throws with a readable message.
   */
  async function syncFromClip(arr, samples, rate, onProgress = () => {}) {
    const x = downsample(samples, rate);
    if (x.length < SR * 8) throw new Error('The preview was too short to learn the timing.');
    const track = await pitchTrack(x, p => onProgress(p * 0.7));
    const melIdx = arr.events.map((e, i) => i).filter(i => arr.events[i].hand === 'R').sort((a, b) => arr.events[a].time - arr.events[b].time);
    const mel = melIdx.map(i => arr.events[i]);
    if (!mel.length || mel[0].oc == null) throw new Error('old-format');
    const clipDur = track.midi.length * track.hop;
    await yieldNow();
    const co = coarseAlign(mel, track, arr.duration + 5);
    onProgress(0.85);
    if (co.agreement < 0.3 || co.overlap < 40) throw new Error('The preview’s melody didn’t match these notes.');
    // Notes the clip covers.
    const sub = [];
    for (let i = 0; i < mel.length; i++) {
      const at = mel[i].time + co.shift;
      if (at > 0.4 && at < clipDur - 0.6) sub.push(i);
    }
    if (sub.length < 6) throw new Error('The preview covers too little of the notes.');
    // DTW expects consecutive notes; the covered notes are a contiguous run.
    // Refine where the clip sits: try nearby offsets, keep the best-fitting alignment.
    let al = null, shift = co.shift;
    for (let d = -1.5; d <= 1.5001; d += 0.1) {
      const sh = co.shift + d;
      const s2 = [];
      for (let i = 0; i < mel.length; i++) { const at = mel[i].time + sh; if (at > 0.4 && at < clipDur - 0.6) s2.push(i); }
      if (s2.length < 6) continue;
      const a = dtwAlign(s2.map(i => mel[i]), track, sh, co.transpose);
      if (a && (!al || a.mean < al.mean)) { al = a; shift = sh; sub.length = 0; sub.push(...s2); }
    }
    if (!al) throw new Error('The preview didn’t line up with the notes.');
    co.shift = shift;
    await yieldNow();
    const newT = mel.map(e => e.time);
    const fitOf = new Float32Array(mel.length).fill(1);
    sub.forEach((i, k) => { newT[i] = al.startF[k] * track.hop + (track.offset || 0) * 0.5 - co.shift; fitOf[i] = al.fit[k]; });

    // Learn each heard line's rhythm (offsets from its first note), from complete, well-matched occurrences.
    const byOcc = new Map();
    mel.forEach((e, i) => { if (!byOcc.has(e.oc)) byOcc.set(e.oc, []); byOcc.get(e.oc).push(i); });
    const inSub = new Set(sub);
    const patterns = new Map();   // ln -> { offsets, fit }
    for (const [oc, idx] of byOcc) {
      if (!idx.every(i => inSub.has(i)) || idx.length < 2) continue;
      const fit = idx.reduce((s, i) => s + fitOf[i], 0) / idx.length;
      if (fit > 0.42) continue;
      const ln = mel[idx[0]].ln;
      const offsets = idx.map(i => newT[i] - newT[idx[0]]);
      if (offsets.some((o, k) => k && o <= offsets[k - 1])) continue;
      if (!patterns.has(ln) || patterns.get(ln).fit > fit) patterns.set(ln, { offsets, fit });
    }
    if (!patterns.size) throw new Error('Couldn’t learn a clear rhythm from the preview.');

    // Real singing speed vs. the estimate, from the lines we heard.
    const ratios = [];
    for (const [oc, idx] of byOcc) {
      if (idx.length < 3 || !idx.every(i => inSub.has(i))) continue;
      const fit = idx.reduce((s, i) => s + fitOf[i], 0) / idx.length;
      const was = mel[idx[idx.length - 1]].time - mel[idx[0]].time, now = newT[idx[idx.length - 1]] - newT[idx[0]];
      if (fit <= 0.42 && was > 0.3 && now > 0.2) ratios.push(now / was);
    }
    ratios.sort((a, b) => a - b);
    const speed = ratios.length ? Math.max(0.45, Math.min(1.3, ratios[ratios.length >> 1])) : 1;
    // Apply learned rhythm to every repeat of those lines (heard ones keep their exact times).
    let changed = 0, scaled = 0;
    const fixedOcc = new Set(), scaledOcc = new Set();
    const ocs = [...byOcc.keys()].sort((a, b) => newT[byOcc.get(a)[0]] - newT[byOcc.get(b)[0]]);
    ocs.forEach((oc, k) => {
      const idx = byOcc.get(oc);
      if (idx.every(i => inSub.has(i))) { changed++; fixedOcc.add(oc); return; }
      if (idx.some(i => mel[i].fx)) return;   // already matched by an earlier clip
      const pat = patterns.get(mel[idx[0]].ln);
      if (!pat || pat.offsets.length !== idx.length) {
        // Never heard: keep the line's start, sing it at the real speed we measured.
        if (speed < 0.97 || speed > 1.03) {
          if (idx.some(i => mel[i].sc)) return;
          const t0 = newT[idx[0]];
          idx.forEach(i => { newT[i] = t0 + (newT[i] - t0) * speed; });
          scaled++; scaledOcc.add(oc);
        }
        return;
      }
      const start = newT[idx[0]];
      const nextOc = ocs[k + 1];
      const limit = nextOc != null ? newT[byOcc.get(nextOc)[0]] - 0.05 : Infinity;
      const span = pat.offsets[pat.offsets.length - 1] + 0.3;
      const scale = start + span > limit ? Math.max(0.5, (limit - start) / span) : 1;
      idx.forEach((i, j) => { newT[i] = start + pat.offsets[j] * scale; });
      changed++; fixedOcc.add(oc);
    });

    // Lines never heard: put them on the song's real beat grid (half-beats), anchored at each line's start.
    const bt = estimateBeat(track);
    const beat = bt && bt.conf > 0.12 ? bt.beat : (arr.synced && arr.synced.beat) || null;
    const quantOcc = new Set();
    // How many real beats one | group takes, learned from the lines we did hear.
    let perGroup = null;
    if (beat && mel[0].gi != null) {
      const ks = [];
      for (const oc of fixedOcc) {
        const idx = byOcc.get(oc);
        if (idx.length < 3) continue;
        const last = idx[idx.length - 1], same = idx.filter(i => mel[i].gi === mel[last].gi);
        const pos = mel[last].gi + same.indexOf(last) / same.length;
        if (pos > 0.5) ks.push((newT[last] - newT[idx[0]]) / (pos * beat));
      }
      ks.sort((a, b) => a - b);
      if (ks.length) perGroup = Math.max(0.5, Math.min(2, ks[ks.length >> 1]));
    }
    if (beat) {
      const grid = beat / 2;
      for (const oc of ocs) {
        const idx = byOcc.get(oc);
        if (fixedOcc.has(oc) || idx.some(i => mel[i].fx || mel[i].q)) continue;
        const t0 = newT[idx[0]];
        if (perGroup) {
          // Lay the line out group by group at the song's real pace.
          idx.forEach(i => {
            const same = idx.filter(j => mel[j].gi === mel[i].gi);
            newT[i] = t0 + (mel[i].gi + same.indexOf(i) / same.length) * perGroup * beat;
          });
        }
        let prev = t0;
        for (let j = 1; j < idx.length; j++) {
          let q = t0 + Math.round((newT[idx[j]] - t0) / grid) * grid;
          if (q <= prev + 0.001) q = prev + grid / 2;      // two quick notes share a half-beat
          newT[idx[j]] = q; prev = q;
        }
        quantOcc.add(oc);
      }
    }

    // Write back: melody times and lengths, chords warped to follow.
    const oldT = mel.map(e => e.time);
    const warp = t => {
      if (t <= oldT[0]) return t + (newT[0] - oldT[0]);
      for (let k = 1; k < oldT.length; k++) if (t <= oldT[k]) {
        const a = oldT[k - 1], b = oldT[k];
        return b > a ? newT[k - 1] + (t - a) / (b - a) * (newT[k] - newT[k - 1]) : newT[k];
      }
      return t + (newT[newT.length - 1] - oldT[oldT.length - 1]);
    };
    const events = arr.events.map(e => ({ ...e }));
    melIdx.forEach((ei, i) => {
      const e = events[ei];
      const next = i + 1 < mel.length ? newT[i + 1] : newT[i] + e.dur;
      e.time = Math.max(0, newT[i]);
      e.dur = Math.max(0.08, Math.min(next - e.time - 0.01, Math.max(e.dur * 2.5, 0.6)));
      if (fixedOcc.has(e.oc)) e.fx = 1;
      if (scaledOcc.has(e.oc)) e.sc = 1;
      if (quantOcc.has(e.oc)) e.q = 1;
    });
    for (const e of events) if (e.hand === 'L') {
      const s0 = warp(e.time), s1 = warp(e.time + e.dur);
      e.time = Math.max(0, s0); e.dur = Math.max(0.1, s1 - s0);
    }
    // Keep the melody strictly in order so labels still line up.
    const melSorted = events.filter(e => e.hand === 'R').sort((a, b) => a.time - b.time);
    for (let i = 0; i + 1 < melSorted.length; i++) if (melSorted[i + 1].time <= melSorted[i].time) melSorted[i + 1].time = melSorted[i].time + 0.02;
    events.sort((a, b) => a.time - b.time || a.pitch - b.pitch);
    const duration = Math.max(...events.map(e => e.time + e.dur));
    onProgress(1);
    const linesLearned = patterns.size;
    return {
      arrangement: { ...arr, events, duration, synced: { at: Date.now(), ver: 3, lines: linesLearned, repeats: changed, scaled, speed, beat } },
      report: { linesLearned, repeats: changed, scaled, speed, beat, onGrid: quantOcc.size, shift: co.shift, transpose: co.transpose, agreement: co.agreement }
    };
  }

  return { SR, downsample, pitchTrack, coarseAlign, dtwAlign, syncFromClip };
})();

/* Browser glue: runs automatically for every song. Uses Apple's and Deezer's free 30 s previews. */
if (typeof window !== 'undefined') {
  const jsonp = (url, param = 'callback') => new Promise((resolve, reject) => {
    const cb = 'dks' + Math.random().toString(36).slice(2);
    const s = document.createElement('script');
    const done = () => { clearTimeout(t); delete window[cb]; s.remove(); };
    const t = setTimeout(() => { done(); reject(new Error('timeout')); }, 10000);
    window[cb] = d => { done(); resolve(d); };
    s.onerror = () => { done(); reject(new Error('blocked')); };
    s.src = url + '&' + param + '=' + cb;
    document.head.appendChild(s);
  });
  const sim = (a, b) => (typeof DK !== 'undefined' && DK.similarity) ? DK.similarity(DK.cleanTitle(a), DK.cleanTitle(b)) : 0;

  async function clipUrls(arr) {
    const urls = [];
    const firstArtist = (arr.artist || '').split(/[,&]/)[0].trim();
    try {
      if (arr.preview) urls.push(arr.preview);
      else {
        const d = await jsonp('https://itunes.apple.com/search?term=' + encodeURIComponent(arr.title + ' ' + firstArtist) + '&entity=song&country=in&limit=5');
        const t = (d.results || []).find(r => r.previewUrl && sim(r.trackName || '', arr.title) >= 0.5);
        if (t) urls.push(t.previewUrl);
      }
    } catch (e) {}
    try {
      const d = await jsonp('https://api.deezer.com/search?q=' + encodeURIComponent(arr.title + ' ' + firstArtist) + '&output=jsonp');
      const t = (d.data || []).find(r => r.preview && sim(r.title || '', arr.title) >= 0.5);
      if (t) urls.push(t.preview);
    } catch (e) {}
    return urls;
  }

  async function loadClip(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const buf = await r.arrayBuffer();
    const Ctx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const audio = await new Ctx(1, 1, 44100).decodeAudioData(buf);
    const n = audio.length, out = new Float32Array(n);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const ch = audio.getChannelData(c);
      for (let i = 0; i < n; i++) out[i] += ch[i] / audio.numberOfChannels;
    }
    return { data: out, rate: audio.sampleRate };
  }

  /** -> { arrangement, note }. Never throws: a failed sync keeps the estimated timing. */
  window.DKAutoSync = async function (arr, onStatus = () => {}) {
    if (!arr || (arr.synced && arr.synced.ver === 3) || !arr.events || !arr.events.some(e => e.oc != null)) return { arrangement: arr, note: '' };
    const work = (async () => {
      onStatus('Matching the timing to the real song…');
      const urls = await clipUrls(arr);
      let cur = { ...arr, synced: null }, lines = 0, speed = null;
      for (const url of urls) {
        try {
          const clip = await loadClip(url);
          const r = await DKSync.syncFromClip(cur, clip.data, clip.rate);
          cur = r.arrangement; lines += r.report.linesLearned; speed = speed || r.report.speed;
        } catch (e) {}
      }
      if (!lines) return { arrangement: { ...arr, synced: { at: Date.now(), ver: 3, lines: 0 } }, note: 'I couldn’t match the timing to the real song, so the rhythm is an estimate.' };
      return { arrangement: cur, note: 'Timing matched to the real song (' + lines + ' line' + (lines === 1 ? '' : 's') + ' learned from previews).' };
    })();
    const timeout = new Promise(res => setTimeout(() => res({ arrangement: arr, note: 'Timing match took too long, so the rhythm is an estimate.' }), 25000));
    try { return await Promise.race([work, timeout]); } catch (e) { return { arrangement: arr, note: '' }; }
  };
}
