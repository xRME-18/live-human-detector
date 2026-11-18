// Live human detector page: lists calls, uploads WAVs, runs a call live and draws the detector's decisions.
// The server pushes the call's 0.5 s blocks on a wall-clock schedule; the page plays the same audio at the same
// speed (started first, so the session clock starts as the audio does) and polls for new decisions.
'use strict';

const TICK_S = 0.5;
const POLL_MS = 250;
const KEEPING_UP_LAG_S = 0.5;

const STATE_TEXT = {
  LIVE: 'A live human is on the line.',
  AUTOMATED: 'Automated audio: an IVR menu, a recorded prompt, hold music or tones.',
  UNKNOWN: 'Not decided: no clear sign yet of a live human or of automated audio.',
};

const CUE_TEXT = {
  music: 'music on the payer’s line (hold music)',
  tone: 'a steady tone on the payer’s line (a beep or a signalling tone)',
  known_recording: 'a recorded voice the voice library knows (a recorded IVR prompt)',
  voice_change: 'a different voice from the one judged live (a transfer or a recording)',
  silence: '30 seconds with neither side speaking',
};
const AUTOMATION_CUES = new Set(['music', 'tone', 'known_recording']);

const ui = Object.fromEntries([
  'call-list', 'calls-hint', 'calls-error', 'run', 'run-call-title', 'run-call-meta', 'run-button', 'stop-button', 'mute-button',
  'run-error', 'audio-note', 'state-card', 'state-name', 'state-plain', 'state-why', 'state-latest', 'announcer',
  'call-clock', 'lag-now', 'lag-max', 'run-status', 'run-status-sub', 'timeline', 'timeline-axis', 'timeline-readout',
  'summary', 'summary-status', 'share-bar', 'share-legend', 'summary-first-live', 'summary-changes',
  'summary-max-lag', 'summary-ticks', 'log', 'log-count', 'player', 'upload-payer', 'payer-options', 'drop-zone',
  'upload-file', 'upload-status', 'upload-error', 'detector-info',
].map((id) => [id.replace(/-(\w)/g, (_, c) => c.toUpperCase()), document.getElementById(id)]));

const app = {
  calls: [],
  maxUploadBytes: 0,
  selected: null,       // the selected call
  audioReady: false,
  run: null,            // the current or last run (see newRun)
  uploading: false,
  colors: null,
};

// ------------------------------------------------------------------ formatting
function formatClock(seconds, tenths = false) {
  const total = tenths ? Math.round(Math.max(0, seconds) * 10) / 10 : Math.floor(Math.max(0, seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const secText = tenths ? secs.toFixed(1).padStart(4, '0') : String(Math.floor(secs)).padStart(2, '0');
  return hours > 0 ? `${hours}:${String(minutes).padStart(2, '0')}:${secText}` : `${minutes}:${secText}`;
}

function formatLag(seconds) {
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(2)} s`;
}

function formatShare(share) {
  return share === null ? '—' : `${(share * 100).toFixed(share > 0 && share < 0.01 ? 1 : 0)}%`;
}

function cueText(cue) {
  return CUE_TEXT[cue] ?? `the “${cue}” cue (no description for it)`;
}

function joinCues(cues) {
  const texts = cues.map(cueText);
  return texts.length < 2 ? texts.join('') : `${texts.slice(0, -1).join(', ')} and ${texts.at(-1)}`;
}

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Plain English for a detector reason string (grant:live_speech, auto:<cue>, revoke:<cue+cue>, reset:<cue>, hold). */
function explainReason(reason) {
  if (reason === 'start') return 'The call has just started. The detector starts at UNKNOWN and waits for evidence.';
  if (reason === 'hold') return 'No new evidence, so the state stays as it was.';
  if (reason === 'grant:live_speech') {
    return 'The speech-sound classifier heard live, conversational speech twice within 5 seconds, ' +
      'and none of it matched a recorded voice in the library.';
  }
  const colon = reason.indexOf(':');
  const kind = colon < 0 ? reason : reason.slice(0, colon);
  const cues = colon < 0 ? [] : reason.slice(colon + 1).split('+').filter(Boolean);
  if (kind === 'auto' && cues.length) return `Heard ${joinCues(cues)}.`;
  if (kind === 'revoke' && cues.length) {
    const automated = cues.some((cue) => AUTOMATION_CUES.has(cue));
    return `LIVE was taken away: ${joinCues(cues)}. ` +
      (automated ? 'That points to automated audio.' : 'The detector is no longer sure a human is there.');
  }
  if (kind === 'reset' && cues.length) {
    return `${capitalise(joinCues(cues))} reset the evidence; the classifier must hear live speech again before LIVE.`;
  }
  return `“${reason}” has no plain-English description yet.`;
}

// ------------------------------------------------------------------ small DOM helpers
function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function showError(element, message) {
  element.textContent = message;
  element.hidden = false;
}

function hideError(element) {
  element.textContent = '';
  element.hidden = true;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const singleColumn = window.matchMedia('(max-width: 959px)');

// ------------------------------------------------------------------ API
async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    throw new Error(`cannot reach the detector server (${error.message}); is web/server.py running?`);
  }
  let payload;
  try {
    payload = await response.json();
  } catch (error) {
    throw new Error(`the server sent an unreadable reply (HTTP ${response.status})`);
  }
  if (!response.ok) throw new Error(payload.error ?? `HTTP ${response.status}`);
  return payload;
}

function postJson(path, body) {
  return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}

// ------------------------------------------------------------------ call list
function coverageBadge(covered) {
  if (covered === true) return node('span', 'badge covered', 'Library knows this payer');
  if (covered === false) return node('span', 'badge uncovered', 'Library has no voices for this payer');
  return node('span', 'badge unstated', 'Payer not stated');
}

function callMeta(call) {
  const parts = [
    node('span', '', call.payer ? `Payer: ${call.payer}` : 'Payer: not stated'),
    node('span', '', formatClock(call.duration_s)),
    coverageBadge(call.library_covers_payer),
  ];
  return parts;
}

function renderCalls() {
  ui.callList.replaceChildren(...app.calls.map((call) => {
    const button = node('button', 'call-card');
    button.type = 'button';
    button.dataset.callId = call.id;
    const title = node('span', 'call-title', call.title);
    if (call.source === 'upload') title.append(node('span', 'tag', 'Uploaded'));
    const meta = node('span', 'call-meta');
    meta.append(...callMeta(call));
    button.append(title, node('span', 'call-desc', call.description), meta);
    button.addEventListener('click', () => selectCall(call.id));
    const item = node('li');
    item.append(button);
    return item;
  }));
  updateCallButtons();
}

function updateCallButtons() {
  const locked = runActive();
  for (const button of ui.callList.querySelectorAll('.call-card')) {
    button.setAttribute('aria-pressed', String(button.dataset.callId === app.selected?.id));
    button.disabled = locked;
  }
  ui.callsHint.textContent = locked ? 'A call is running. Stop it to pick another call.'
    : 'Pick a call, then press Run live.';
}

async function loadCalls() {
  hideError(ui.callsError);
  let payload;
  try {
    payload = await api('/api/calls');
  } catch (error) {
    showError(ui.callsError, `Could not load the calls: ${error.message}.`);
    ui.detectorInfo.textContent = 'The detector server is not reachable.';
    return false;
  }
  app.calls = payload.calls;
  app.maxUploadBytes = payload.max_upload_bytes;
  ui.payerOptions.replaceChildren(...payload.library_payers.map((payer) => {
    const option = node('option');
    option.value = payer;
    return option;
  }));
  ui.detectorInfo.textContent = `Detector running on ${payload.detector.device}; ` +
    `voice library with ${payload.detector.library_voices} recorded voices.`;
  renderCalls();
  return true;
}

function selectCall(callId, { scroll = true } = {}) {
  if (runActive()) return;
  const call = app.calls.find((candidate) => candidate.id === callId);
  if (!call) return;
  app.selected = call;
  app.run = null;
  updateCallButtons();
  ui.runCallTitle.textContent = call.title;
  ui.runCallMeta.replaceChildren(...callMeta(call));
  hideError(ui.runError);
  resetRunView();
  loadAudio(call);
  if (scroll && singleColumn.matches) ui.run.scrollIntoView({ block: 'start' });
}

// ------------------------------------------------------------------ audio
function loadAudio(call) {
  app.audioReady = false;
  ui.player.preload = 'auto';
  ui.player.src = `/api/calls/${encodeURIComponent(call.id)}/audio`;
  ui.player.load();
  updateControls();
}

async function explainAudioError() {
  const call = app.selected;
  if (!call) return;
  const code = ui.player.error ? ui.player.error.code : 'unknown';
  let detail = `media error ${code}`;
  try {
    const response = await fetch(`/api/calls/${encodeURIComponent(call.id)}/audio`, { headers: { Range: 'bytes=0-0' } });
    if (!response.ok) detail = (await response.json()).error;
  } catch (error) {
    detail = `${detail}; the server is not reachable (${error.message})`;
  }
  showError(ui.runError, `The audio of “${call.title}” could not be loaded: ${detail}.`);
  if (runActive()) stopRun('the audio failed');
}

ui.player.addEventListener('canplay', () => {
  app.audioReady = true;
  updateControls();
});
ui.player.addEventListener('error', () => {
  if (ui.player.getAttribute('src')) explainAudioError();
});
ui.player.addEventListener('waiting', () => {
  if (!runActive()) return;
  ui.audioNote.textContent = 'The audio is buffering; the detector keeps to its schedule, so they may drift apart.';
  ui.audioNote.hidden = false;
});
ui.player.addEventListener('playing', () => { ui.audioNote.hidden = true; });

ui.muteButton.addEventListener('click', () => {
  ui.player.muted = !ui.player.muted;
  ui.muteButton.setAttribute('aria-pressed', String(ui.player.muted));
  ui.muteButton.textContent = ui.player.muted ? 'Unmute' : 'Mute';
});

// ------------------------------------------------------------------ run lifecycle
function selectedSpeed() {
  return Number(document.querySelector('input[name="speed"]:checked').value);
}

function newRun(call, speed) {
  return {
    call, speed,
    phase: 'starting',            // starting -> running -> stopping -> ended
    sessionId: null,
    next: 0,                      // index of the next decision to fetch
    runs: [{ start: 0, end: 0, state: 'UNKNOWN', reason: 'start' }],  // state runs tiling [0, lastT]
    lastT: 0,
    latest: null,                 // the latest decision
    evidence: { t: 0, reason: 'start' },  // the latest decision whose reason is not "hold"
    lag: null,
    status: 'starting',
    durationS: call.duration_s,
  };
}

function runActive() {
  return app.run !== null && app.run.phase !== 'ended';
}

async function startRun() {
  const call = app.selected;
  if (!call || runActive()) return;
  hideError(ui.runError);
  const speed = selectedSpeed();
  const run = newRun(call, speed);
  app.run = run;
  resetRunView();
  renderState(run, true);
  appendLog(run.runs[0]);
  updateControls();
  // Start the audio inside the click (browsers allow playback only then); the session starts once it plays.
  ui.player.defaultPlaybackRate = speed;
  ui.player.playbackRate = speed;
  ui.player.currentTime = 0;
  try {
    await ui.player.play();
  } catch (error) {
    endRunLocally(run, `The browser did not start the audio: ${error.message}.`);
    return;
  }
  let payload;
  try {
    payload = await postJson('/api/sessions', { call_id: call.id, speed });
  } catch (error) {
    ui.player.pause();
    endRunLocally(run, `The detector did not start: ${error.message}.`);
    return;
  }
  if (app.run !== run) return;
  run.sessionId = payload.session.id;
  run.phase = 'running';
  applySnapshot(run, payload.session);
  updateControls();
  requestAnimationFrame(frame);
  pollLoop(run);
}

async function pollLoop(run) {
  while (app.run === run && run.phase === 'running') {
    await sleep(POLL_MS);
    if (app.run !== run || run.phase !== 'running') return;
    try {
      const payload = await api(`/api/sessions/${run.sessionId}?since=${run.next}`);
      applySnapshot(run, payload.session);
    } catch (error) {
      ui.player.pause();
      endRunLocally(run, `Lost contact with the detector: ${error.message}.`);
    }
  }
}

async function stopRun(why) {
  const run = app.run;
  if (!run || run.phase !== 'running') return;
  run.phase = 'stopping';
  ui.player.pause();
  updateControls();
  try {
    const payload = await api(`/api/sessions/${run.sessionId}/stop?since=${run.next}`, { method: 'POST' });
    applySnapshot(run, payload.session);
  } catch (error) {
    endRunLocally(run, `Stopping (${why}) failed: ${error.message}.`);
  }
}

function applySnapshot(run, session) {
  // A poll and the stop reply can overlap: skip decisions already applied, ignore replies older than what we have.
  if (run.phase === 'ended' || session.next < run.next) return;
  if (session.since > run.next) {
    endRunLocally(run, `The page missed decisions ${run.next}–${session.since - 1}; run the call again.`);
    return;
  }
  for (const decision of session.decisions.slice(run.next - session.since)) addDecision(run, decision);
  run.next = session.next;
  run.lag = session.lag;
  run.status = session.status;
  run.durationS = session.duration_s;
  renderState(run, false);
  renderLag(run);
  renderStatus(run, session);
  if (session.status !== 'running') finishRun(run, session);
}

function addDecision(run, decision) {
  const current = run.runs.at(-1);
  if (decision.state !== current.state) {
    current.end = decision.t;
    const next = { start: decision.t, end: decision.t, state: decision.state, reason: decision.reason };
    run.runs.push(next);
    appendLog(next);
    announce(next);
  } else {
    current.end = decision.t;
  }
  run.lastT = decision.t;
  run.latest = decision;
  if (decision.reason !== 'hold') run.evidence = { t: decision.t, reason: decision.reason };
}

function finishRun(run, session) {
  run.phase = 'ended';
  if (session.status === 'error') {
    ui.player.pause();
    showError(ui.runError, `The detector stopped with an error: ${session.error}`);
  } else if (session.status === 'stopped') {
    ui.player.pause();
  }
  renderSummary(run, session);
  updateControls();
  drawTimeline();
}

function endRunLocally(run, message) {
  if (app.run !== run) return;
  run.phase = 'ended';
  run.status = 'error';
  showError(ui.runError, message);
  ui.runStatus.textContent = 'Not running';
  ui.runStatusSub.textContent = '';
  updateControls();
}

// ------------------------------------------------------------------ rendering: controls, state, lag, status
function updateControls() {
  const active = runActive();
  const phase = app.run?.phase;
  ui.runButton.disabled = !app.selected || !app.audioReady || active;
  ui.runButton.textContent = active ? (phase === 'starting' ? 'Starting…' : 'Running…')
    : (app.selected && !app.audioReady ? 'Loading audio…' : 'Run live');
  ui.stopButton.disabled = phase !== 'running';
  for (const input of document.querySelectorAll('input[name="speed"]')) input.disabled = active;
  updateCallButtons();
}

function renderState(run, force) {
  const state = run.runs.at(-1).state;
  const card = ui.stateCard;
  if (force || card.dataset.state !== state) {
    card.dataset.state = state;
    ui.stateName.textContent = state;
    ui.statePlain.textContent = STATE_TEXT[state];
  }
  const why = `${explainReason(run.evidence.reason)} (${run.evidence.reason}, at ${formatClock(run.evidence.t, true)})`;
  if (ui.stateWhy.textContent !== why) ui.stateWhy.textContent = why;
  ui.stateLatest.textContent = run.latest
    ? `Latest decision: ${formatClock(run.latest.t, true)} · ${run.latest.reason}` : 'Waiting for the first decision…';
}

function announce(stateRun) {
  ui.announcer.textContent = `${stateRun.state} at ${formatClock(stateRun.start, true)}. ${explainReason(stateRun.reason)}`;
}

function renderLag(run) {
  if (!run.lag) return;
  const behind = run.lag.current_s > KEEPING_UP_LAG_S;
  ui.lagNow.textContent = `${formatLag(run.lag.current_s)} · ${behind ? 'falling behind' : 'keeping up'}`;
  ui.lagNow.classList.toggle('behind', behind);
  ui.lagMax.textContent = `max ${formatLag(run.lag.max_s)}`;
}

function renderStatus(run, session) {
  const labels = { running: 'Running', finished: 'Finished', stopped: 'Stopped', error: 'Error' };
  ui.runStatus.textContent = `${labels[session.status] ?? session.status} · ${run.speed}×`;
  ui.runStatusSub.textContent = session.status === 'stopped' && session.stop_reason ? session.stop_reason
    : `${session.next} decisions`;
}

function updateClock() {
  const duration = app.run?.durationS ?? app.selected?.duration_s ?? 0;
  ui.callClock.textContent = `${formatClock(playheadTime())} / ${formatClock(duration)}`;
}

function playheadTime() {
  return app.run ? ui.player.currentTime : 0;
}

// ------------------------------------------------------------------ rendering: timeline
function readColors() {
  const style = getComputedStyle(document.documentElement);
  const value = (name) => style.getPropertyValue(name).trim();
  app.colors = {
    LIVE: value('--live'), AUTOMATED: value('--auto'), UNKNOWN: value('--unknown'),
    pending: value('--pending'), stripe: value('--auto-stripe'), playhead: value('--playhead'), border: value('--border'),
  };
  app.colors.pattern = null;
}

function stripePattern(ctx) {
  if (app.colors.pattern) return app.colors.pattern;
  const tile = document.createElement('canvas');
  tile.width = tile.height = 8;
  const tileCtx = tile.getContext('2d');
  tileCtx.strokeStyle = app.colors.stripe;
  tileCtx.lineWidth = 2;
  tileCtx.beginPath();
  tileCtx.moveTo(-2, 10); tileCtx.lineTo(10, -2);
  tileCtx.moveTo(-2, 2); tileCtx.lineTo(2, -2);
  tileCtx.moveTo(6, 10); tileCtx.lineTo(10, 6);
  tileCtx.stroke();
  app.colors.pattern = ctx.createPattern(tile, 'repeat');
  return app.colors.pattern;
}

function timelineDuration() {
  return app.run?.durationS ?? app.selected?.duration_s ?? 0;
}

function drawTimeline() {
  const canvas = ui.timeline;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!app.colors) readColors();
  const top = 6;
  const barHeight = height - 12;
  ctx.fillStyle = app.colors.pending;
  ctx.fillRect(0, top, width, barHeight);
  const duration = timelineDuration();
  if (!duration) return;
  const x = (t) => Math.min(width, Math.max(0, (t / duration) * width));
  if (app.run) {
    for (const stateRun of app.run.runs) {
      const left = x(stateRun.start);
      const right = x(stateRun.end);
      if (right <= left) continue;
      ctx.fillStyle = app.colors[stateRun.state];
      ctx.fillRect(left, top, right - left, barHeight);
      if (stateRun.state === 'AUTOMATED') {
        ctx.fillStyle = stripePattern(ctx);
        ctx.fillRect(left, top, right - left, barHeight);
      }
    }
    const head = Math.round(x(playheadTime())) + 0.5;
    ctx.fillStyle = app.colors.playhead;
    ctx.fillRect(head - 1, 0, 2, height);
    ctx.beginPath();
    ctx.moveTo(head - 5, 0); ctx.lineTo(head + 5, 0); ctx.lineTo(head, 6);
    ctx.closePath();
    ctx.fill();
  }
}

function renderAxis() {
  const duration = timelineDuration();
  const width = ui.timeline.clientWidth;
  ui.timelineAxis.replaceChildren();
  if (!duration || !width) return;
  const steps = [10, 15, 30, 60, 120, 180, 300, 600, 900, 1800, 3600];
  const maxLabels = Math.max(2, Math.floor(width / 64));
  const step = steps.find((candidate) => duration / candidate <= maxLabels) ?? steps.at(-1);
  for (let t = 0; t <= duration - step * 0.4; t += step) {
    const label = node('span', '', formatClock(t));
    label.style.left = `${(t / duration) * 100}%`;
    ui.timelineAxis.append(label);
  }
}

function describeMoment(clientX) {
  const run = app.run;
  const rect = ui.timeline.getBoundingClientRect();
  const duration = timelineDuration();
  if (!duration || rect.width === 0) return;
  const t = Math.min(duration, Math.max(0, ((clientX - rect.left) / rect.width) * duration));
  if (!run || t > run.lastT) {
    ui.timelineReadout.textContent = `${formatClock(t, true)}: not reached yet.`;
    return;
  }
  const stateRun = run.runs.findLast((candidate) => candidate.start <= t) ?? run.runs[0];
  ui.timelineReadout.textContent = `${formatClock(t, true)}: ${stateRun.state} ` +
    `(since ${formatClock(stateRun.start, true)}, ${stateRun.reason})`;
}

ui.timeline.addEventListener('pointermove', (event) => describeMoment(event.clientX));
ui.timeline.addEventListener('pointerdown', (event) => describeMoment(event.clientX));
ui.timeline.addEventListener('pointerleave', () => {
  ui.timelineReadout.textContent = 'Point at or tap the timeline to see the state at that moment.';
});

function frame() {
  drawTimeline();
  updateClock();
  const keepGoing = runActive() || (!ui.player.paused && !ui.player.ended);
  if (keepGoing) requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ rendering: log and summary
function appendLog(stateRun) {
  const item = node('li', 'log-item');
  item.dataset.state = stateRun.state;
  const chip = node('span', 'chip', stateRun.state);
  chip.dataset.state = stateRun.state;
  item.append(node('span', 'log-time', formatClock(stateRun.start, true)), chip,
    node('code', 'log-reason', stateRun.reason), node('span', 'log-text', explainReason(stateRun.reason)));
  ui.log.prepend(item);
  ui.logCount.textContent = `(${ui.log.children.length - 1})`;
}

function renderSummary(run, session) {
  const summary = session.summary;
  const end = formatClock(summary.call_time_s, true);
  const statusText = {
    finished: `Finished: the whole call (${end}) at ${run.speed}×.`,
    stopped: `Stopped at ${end} of ${formatClock(run.durationS)} (${session.stop_reason}).`,
    error: `Ended with an error at ${end}: ${session.error}`,
  };
  ui.summaryStatus.textContent = statusText[session.status] ?? session.status;
  const states = ['LIVE', 'AUTOMATED', 'UNKNOWN'];
  ui.shareBar.replaceChildren(...states.filter((state) => summary.states[state].share).map((state) => {
    const part = node('span');
    part.dataset.state = state;
    part.style.width = `${summary.states[state].share * 100}%`;
    return part;
  }));
  ui.shareBar.setAttribute('aria-label', states.map((state) =>
    `${state} ${formatShare(summary.states[state].share)}`).join(', '));
  ui.shareLegend.replaceChildren(...states.map((state) => {
    const item = node('li');
    const swatch = node('span', 'swatch');
    swatch.dataset.state = state;
    const label = node('strong', '', `${state} ${formatShare(summary.states[state].share)}`);
    item.append(swatch, label, node('span', '', `(${formatClock(summary.states[state].seconds)})`));
    return item;
  }));
  ui.summaryFirstLive.textContent = summary.first_live_s === null ? 'never' : formatClock(summary.first_live_s, true);
  ui.summaryChanges.textContent = String(summary.state_changes);
  ui.summaryMaxLag.textContent = formatLag(summary.max_lag_s);
  ui.summaryTicks.textContent = `${summary.ticks} × 0.5 s`;
  ui.summary.hidden = false;
}

function resetRunView() {
  ui.log.replaceChildren();
  ui.logCount.textContent = '';
  ui.summary.hidden = true;
  ui.audioNote.hidden = true;
  ui.lagNow.textContent = '—';
  ui.lagNow.classList.remove('behind');
  ui.lagMax.textContent = '';
  ui.runStatus.textContent = app.selected ? 'Ready' : 'Idle';
  ui.runStatusSub.textContent = '';
  ui.timelineReadout.textContent = 'Point at or tap the timeline to see the state at that moment.';
  if (!app.run) {
    ui.stateCard.dataset.state = 'IDLE';
    ui.stateName.textContent = '—';
    ui.statePlain.textContent = app.selected ? 'Press Run live to start.' : 'Pick a call and press Run live.';
    ui.stateWhy.textContent = '';
    ui.stateLatest.textContent = '';
  }
  renderAxis();
  drawTimeline();
  updateClock();
}

// ------------------------------------------------------------------ upload
function setUploadBusy(busy) {
  app.uploading = busy;
  ui.dropZone.classList.toggle('busy', busy);
  ui.uploadFile.disabled = busy;
}

async function uploadFiles(files) {
  if (app.uploading) return;
  hideError(ui.uploadError);
  setUploadBusy(true);
  const failures = [];
  let lastAdded = null;
  for (const file of files) {
    const failure = await uploadOne(file);
    if (failure) failures.push(failure); else lastAdded = file.name;
  }
  setUploadBusy(false);
  ui.uploadFile.value = '';
  if (failures.length) showError(ui.uploadError, failures.join('\n'));
  ui.uploadStatus.textContent = lastAdded ? `Added “${lastAdded}” to the calls.` : '';
}

/** Upload one file; returns an error message, or null when the call was added. */
async function uploadOne(file) {
  if (file.size > app.maxUploadBytes) {
    return `“${file.name}” was not added: ${(file.size / 1e6).toFixed(1)} MB is over the ` +
      `${(app.maxUploadBytes / 1e6).toFixed(0)} MB limit.`;
  }
  ui.uploadStatus.textContent = `Uploading “${file.name}”…`;
  let payload;
  try {
    payload = await api('/api/uploads', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': encodeURIComponent(file.name),
        'X-Payer': encodeURIComponent(ui.uploadPayer.value.trim()),
      },
      body: file,
    });
  } catch (error) {
    return `“${file.name}” was not added: ${error.message}.`;
  }
  app.calls.push(payload.call);
  renderCalls();
  if (!runActive()) selectCall(payload.call.id);
  return null;
}

ui.uploadFile.addEventListener('change', () => {
  if (ui.uploadFile.files.length) uploadFiles([...ui.uploadFile.files]);
});

for (const type of ['dragenter', 'dragover']) {
  ui.dropZone.addEventListener(type, (event) => {
    event.preventDefault();
    if (!app.uploading) ui.dropZone.classList.add('dragging');
  });
}
for (const type of ['dragleave', 'drop']) {
  ui.dropZone.addEventListener(type, () => ui.dropZone.classList.remove('dragging'));
}
ui.dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  const files = [...event.dataTransfer.files];
  if (files.length) uploadFiles(files);
});
// A file dropped anywhere else must not make the browser leave the page.
window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());

// ------------------------------------------------------------------ wiring
ui.runButton.addEventListener('click', startRun);
ui.stopButton.addEventListener('click', () => stopRun('the Stop button'));

window.addEventListener('pagehide', () => {
  const run = app.run;
  if (run && run.sessionId && run.phase === 'running') navigator.sendBeacon(`/api/sessions/${run.sessionId}/stop`);
});

window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  readColors();
  drawTimeline();
});

new ResizeObserver(() => {
  renderAxis();
  drawTimeline();
}).observe(ui.timeline);

(async function init() {
  updateControls();
  resetRunView();
  if (await loadCalls() && app.calls.length) selectCall(app.calls[0].id, { scroll: false });
})();
