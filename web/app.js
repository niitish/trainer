const POLL_INTERVAL_MS = 1000;
const CONFETTI_PARTICLES = 68;
const CONFETTI_COLORS = ["#f2f2f0", "#cfcfcc", "#9a9a9d", "#6e6e72"];

const EXERCISE_LABELS = {
  squat: "Squat",
  pushup: "Push-up",
  pullup: "Pull-up",
};

/**
 * @typedef {object} JobRep
 * @property {number} index
 * @property {number} score
 * @property {string[]} issues
 * @property {number} timestamp_s
 * @property {number} start_s
 * @property {number} end_s
 */

/**
 * @typedef {object} JobResult
 * @property {number} score
 * @property {string} summary
 * @property {string[]} strengths
 * @property {string[]} issues
 * @property {JobRep[]} reps
 */

/**
 * @typedef {object} Job
 * @property {string} job_id
 * @property {"queued" | "processing" | "done" | "failed"} status
 * @property {number} progress
 * @property {string} stage
 * @property {string | null} error
 * @property {string | null} exercise
 * @property {string | null} detected_exercise
 * @property {number | null} detection_confidence
 * @property {JobResult | null} result
 */

/**
 * @typedef {object} ConfettiParticle
 * @property {number} x
 * @property {number} y
 * @property {number} vx
 * @property {number} vy
 * @property {number} gravity
 * @property {number} drag
 * @property {number} size
 * @property {number} rotation
 * @property {number} spin
 * @property {string} color
 * @property {number} life
 * @property {number} maxLife
 * @property {"rect" | "circle"} shape
 */

/** @type {ConfettiParticle[]} */
const confettiParticles = [];
let confettiFrameId = 0;
let confettiLastTime = 0;
let confettiDpr = 1;

/** @type {AudioContext | null} */
let audioContext = null;

function isRecord(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function sleep(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function detailToMessage(value) {
  if (typeof value === "string" && value.trim()) {
    return value.trim();
  }
  if (Array.isArray(value)) {
    const messages = value
      .map((item) =>
        isRecord(item) && typeof item.msg === "string" && item.msg.trim() ? item.msg.trim() : "",
      )
      .filter((item) => item.length > 0);
    if (messages.length > 0) {
      return messages.join("; ");
    }
  }
  return "";
}

function payloadMessage(payload) {
  if (!isRecord(payload)) {
    return "";
  }
  return (
    detailToMessage(payload.detail) ||
    detailToMessage(payload.error) ||
    detailToMessage(payload.message)
  );
}

function statusFallbackMessage(status, statusText) {
  if (status === 413) {
    return "The video is too large to upload.";
  }
  if (status === 415) {
    return "That video format is not supported.";
  }
  if (status === 404) {
    return "That job could not be found.";
  }
  if (status === 422) {
    return "The upload was rejected. Check the file and try again.";
  }
  if (status >= 500) {
    return "The server hit an error. Please try again in a moment.";
  }
  const suffix = statusText ? ` ${statusText}` : "";
  return `Request failed (${status}${suffix}).`;
}

async function readErrorMessage(response) {
  let message = "";
  try {
    message = payloadMessage(await response.json());
  } catch {
    // body was not json, fall back to status based copy
  }
  return message || statusFallbackMessage(response.status, response.statusText);
}

async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }
  try {
    return await response.json();
  } catch {
    throw new Error("The server sent an unreadable response.");
  }
}

/**
 * upload a workout video and start a grading job.
 *
 * @param {File} file
 * @param {(fraction: number) => void} [onProgress]
 * @returns {Promise<{ job_id: string }>}
 */
export function uploadVideo(file, onProgress) {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.setRequestHeader("Accept", "application/json");
    xhr.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable || typeof onProgress !== "function") {
        return;
      }
      onProgress(clamp(event.loaded / event.total, 0, 1));
    });
    xhr.addEventListener("load", () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch {
        payload = null;
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        const message =
          payloadMessage(payload) || statusFallbackMessage(xhr.status, xhr.statusText);
        reject(new Error(message));
        return;
      }
      if (!isRecord(payload) || typeof payload.job_id !== "string" || payload.job_id.length === 0) {
        reject(new Error("The server did not return a job id."));
        return;
      }
      if (typeof onProgress === "function") {
        onProgress(1);
      }
      resolve({ job_id: payload.job_id });
    });
    xhr.addEventListener("error", () => {
      reject(new Error("Could not reach the server. Check your connection and try again."));
    });
    xhr.addEventListener("abort", () => {
      reject(new Error("The upload was cancelled."));
    });
    xhr.send(formData);
  });
}

/**
 * fetch the current state of a grading job.
 *
 * @param {string} jobId
 * @returns {Promise<Job>}
 */
export async function getJob(jobId) {
  const payload = await requestJson(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "GET",
    headers: { Accept: "application/json" },
  });
  if (!isRecord(payload)) {
    throw new Error("The server sent an unreadable response.");
  }
  return /** @type {Job} */ (payload);
}

function normalizeScore(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return 0;
  }
  return clamp(Math.round(numeric), 0, 100);
}

function tierForScore(score) {
  if (score < 40) {
    return "rookie";
  }
  if (score < 60) {
    return "regular";
  }
  if (score < 80) {
    return "iron";
  }
  if (score < 95) {
    return "beast";
  }
  return "legend";
}

function rankTitle(score) {
  if (score < 40) {
    return "Rookie";
  }
  if (score < 60) {
    return "Gym Regular";
  }
  if (score < 80) {
    return "Iron Disciple";
  }
  if (score < 95) {
    return "Beast";
  }
  return "Legend";
}

function formatTime(seconds) {
  const numeric = Number(seconds);
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return "0:00.0";
  }
  const totalTenths = Math.round(numeric * 10);
  const minutes = Math.floor(totalTenths / 600);
  const secs = Math.floor((totalTenths % 600) / 10);
  const tenths = totalTenths % 10;
  return `${minutes}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function getAudioContext() {
  if (typeof window === "undefined") {
    return null;
  }
  if (audioContext) {
    return audioContext;
  }
  const audioWindow = /** @type {Window & { webkitAudioContext?: typeof AudioContext }} */ (window);
  const AudioCtor = window.AudioContext ?? audioWindow.webkitAudioContext;
  if (!AudioCtor) {
    return null;
  }
  try {
    audioContext = new AudioCtor();
  } catch {
    return null;
  }
  return audioContext;
}

function playRepBeep(score) {
  const context = getAudioContext();
  if (!context) {
    return;
  }
  try {
    if (context.state === "suspended") {
      const resumed = context.resume();
      if (resumed && typeof resumed.catch === "function") {
        resumed.catch(() => {});
      }
    }
    const now = context.currentTime;
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    const isPerfect = score >= 95;
    oscillator.type = "triangle";
    oscillator.frequency.setValueAtTime(isPerfect ? 1040 : 720, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(isPerfect ? 0.14 : 0.09, now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
    oscillator.connect(gain);
    gain.connect(context.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.095);
    oscillator.addEventListener("ended", () => {
      oscillator.disconnect();
      gain.disconnect();
    });
  } catch {
    // audio is optional, never block rep selection on it
  }
}

function getConfettiSurface() {
  if (typeof document === "undefined") {
    return null;
  }
  const canvas = document.getElementById("confetti");
  if (!(canvas instanceof HTMLCanvasElement)) {
    return null;
  }
  const context = canvas.getContext("2d");
  if (!context) {
    return null;
  }
  return { canvas, context };
}

function launchConfetti(originElement) {
  if (typeof window === "undefined") {
    return;
  }
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return;
  }
  const surface = getConfettiSurface();
  if (!surface) {
    return;
  }
  const { canvas } = surface;
  const width = Math.max(1, window.innerWidth);
  const height = Math.max(1, window.innerHeight);
  confettiDpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(width * confettiDpr);
  canvas.height = Math.floor(height * confettiDpr);

  const rect = originElement.getBoundingClientRect();
  const originX = clamp(rect.left + rect.width / 2, 16, width - 16);
  const originY = clamp(rect.top + rect.height / 2, 16, height - 16);

  for (let index = 0; index < CONFETTI_PARTICLES; index += 1) {
    const angle = -Math.PI / 2 + (Math.random() - 0.5) * Math.PI * 1.45;
    const speed = 6 + Math.random() * 9;
    confettiParticles.push({
      x: originX,
      y: originY,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed - 1.5,
      gravity: 0.28 + Math.random() * 0.08,
      drag: 0.985,
      size: 5 + Math.random() * 5,
      rotation: Math.random() * Math.PI * 2,
      spin: (Math.random() - 0.5) * 0.35,
      color: CONFETTI_COLORS[Math.floor(Math.random() * CONFETTI_COLORS.length)] ?? "#b9f24c",
      life: 0,
      maxLife: 52 + Math.floor(Math.random() * 34),
      shape: Math.random() < 0.3 ? "circle" : "rect",
    });
  }

  if (!confettiFrameId) {
    confettiLastTime = 0;
    confettiFrameId = requestAnimationFrame(stepConfetti);
  }
}

function stepConfetti(timestamp) {
  const surface = getConfettiSurface();
  if (!surface) {
    confettiFrameId = 0;
    confettiParticles.length = 0;
    return;
  }
  const { canvas, context } = surface;
  const width = Math.max(1, window.innerWidth);
  const height = Math.max(1, window.innerHeight);
  const pixelWidth = Math.floor(width * confettiDpr);
  const pixelHeight = Math.floor(height * confettiDpr);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  context.setTransform(confettiDpr, 0, 0, confettiDpr, 0, 0);
  context.clearRect(0, 0, width, height);

  const delta =
    confettiLastTime === 0 ? 1 : Math.min((timestamp - confettiLastTime) / 16.6667, 2.5);
  confettiLastTime = timestamp;

  for (let index = confettiParticles.length - 1; index >= 0; index -= 1) {
    const particle = confettiParticles[index];
    if (!particle) {
      continue;
    }
    particle.life += delta;
    particle.vx *= Math.pow(particle.drag, delta);
    particle.vy = particle.vy * Math.pow(particle.drag, delta) + particle.gravity * delta;
    particle.x += particle.vx * delta;
    particle.y += particle.vy * delta;
    particle.rotation += particle.spin * delta;
    if (particle.life >= particle.maxLife || particle.y > height + 40) {
      confettiParticles.splice(index, 1);
      continue;
    }
    const alpha = clamp((particle.maxLife - particle.life) / 14, 0, 1);
    context.save();
    context.globalAlpha = alpha;
    context.translate(particle.x, particle.y);
    context.rotate(particle.rotation);
    context.fillStyle = particle.color;
    if (particle.shape === "circle") {
      context.beginPath();
      context.arc(0, 0, particle.size / 2, 0, Math.PI * 2);
      context.fill();
    } else {
      context.fillRect(
        -particle.size / 2,
        -particle.size / 3,
        particle.size,
        (particle.size * 2) / 3,
      );
    }
    context.restore();
  }

  if (confettiParticles.length > 0) {
    confettiFrameId = requestAnimationFrame(stepConfetti);
  } else {
    confettiFrameId = 0;
    context.setTransform(confettiDpr, 0, 0, confettiDpr, 0, 0);
    context.clearRect(0, 0, width, height);
  }
}

function resetConfetti() {
  if (confettiFrameId) {
    cancelAnimationFrame(confettiFrameId);
    confettiFrameId = 0;
  }
  confettiParticles.length = 0;
  confettiLastTime = 0;
  const surface = getConfettiSurface();
  if (!surface) {
    return;
  }
  const { canvas, context } = surface;
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.clearRect(0, 0, canvas.width, canvas.height);
}

function byId(id) {
  const element = document.getElementById(id);
  if (!element) {
    throw new Error(`Missing element #${id}`);
  }
  return element;
}

function init() {
  const form = /** @type {HTMLFormElement} */ (byId("upload-form"));
  const fileInput = /** @type {HTMLInputElement} */ (byId("file-input"));
  const submitBtn = /** @type {HTMLButtonElement} */ (byId("submit-btn"));
  const formError = byId("form-error");
  const progressSteps = /** @type {HTMLOListElement} */ (byId("progress-steps"));
  const uploadStep = byId("step-upload");
  const uploadPercent = byId("upload-percent");
  const uploadFile = byId("upload-file");
  const uploadBar = byId("upload-bar");
  const uploadFill = byId("upload-fill");
  const processingJob = byId("processing-job");
  const newVideoBtn = /** @type {HTMLButtonElement} */ (byId("new-video-btn"));
  const video = /** @type {HTMLVideoElement} */ (byId("overlay-video"));
  const videoError = byId("video-error");
  const scoreCard = byId("score-card");
  const scoreRing = byId("score-ring");
  const scoreNumber = byId("score-number");
  const rankTitleEl = byId("rank-title");
  const resultMeta = byId("result-meta");
  const detectedExercise = byId("detected-exercise");
  const resultSummary = byId("result-summary");
  const resultStrengths = byId("result-strengths");
  const resultIssues = byId("result-issues");
  const repList = /** @type {HTMLOListElement} */ (byId("rep-list"));
  const noReps = byId("no-reps");
  const failedMessage = byId("failed-message");
  const retryBtn = /** @type {HTMLButtonElement} */ (byId("retry-btn"));
  const announcer = byId("announcer");
  const dropzone = byId("dropzone");
  const fileLabel = byId("file-label");

  const DEFAULT_FILE_LABEL = fileLabel.textContent ?? "Drop a clip or browse";

  const stateSections = {
    idle: byId("state-idle"),
    progress: byId("state-progress"),
    done: byId("state-done"),
    failed: byId("state-failed"),
  };

  const ANALYSIS_STEPS = [
    { key: "prepare", label: "Preparing clip", stages: ["queued", "starting", "probe+decode"] },
    { key: "pose", label: "Tracking pose", stages: ["pose"] },
    { key: "reps", label: "Measuring reps", stages: ["smooth", "calibrate", "detect", "exercise.analyze"] },
    { key: "grade", label: "Grading form", stages: ["grade"] },
    { key: "overlay", label: "Rendering overlay", stages: ["overlay"] },
  ];
  /** @type {Map<string, string>} */
  const STAGE_TO_STEP = new Map();
  for (const step of ANALYSIS_STEPS) {
    for (const stage of step.stages) {
      STAGE_TO_STEP.set(stage, step.key);
    }
  }

  let activeToken = 0;
  /** @type {HTMLButtonElement | null} */
  let selectedRepButton = null;
  /** @type {(() => void) | null} */
  let pendingSeek = null;
  /** @type {Map<string, { item: HTMLLIElement, value: HTMLElement, track: HTMLElement, fill: HTMLElement }>} */
  const analysisStepEls = new Map();
  /** @type {string | null} */
  let activeAnalysisKey = null;

  function announce(message) {
    announcer.textContent = message;
  }

  function showState(name) {
    for (const [key, section] of Object.entries(stateSections)) {
      section.hidden = key !== name;
    }
    const heading = stateSections[name].querySelector(".state-title");
    if (heading instanceof HTMLElement) {
      heading.focus({ preventScroll: true });
    }
  }

  function showFormError(message) {
    formError.textContent = message;
    formError.hidden = false;
  }

  function clearFormError() {
    formError.textContent = "";
    formError.hidden = true;
  }

  function setFormBusy(isBusy) {
    submitBtn.disabled = isBusy;
    fileInput.disabled = isBusy;
  }

  function setFileDisplay() {
    const file = fileInput.files && fileInput.files.length > 0 ? fileInput.files[0] : null;
    if (file) {
      fileLabel.textContent = file.name;
      dropzone.classList.add("has-file");
    } else {
      fileLabel.textContent = DEFAULT_FILE_LABEL;
      dropzone.classList.remove("has-file");
    }
  }

  function errorToMessage(error) {
    if (error instanceof Error && error.message.trim()) {
      return error.message;
    }
    return "Something went wrong. Please try again.";
  }

  function clearPendingSeek() {
    if (pendingSeek) {
      video.removeEventListener("loadedmetadata", pendingSeek);
      pendingSeek = null;
    }
  }

  function seekVideo(seconds) {
    const target = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
    clearPendingSeek();
    const startPlayback = () => {
      pendingSeek = null;
      video.currentTime = target;
      const attempt = video.play();
      if (attempt && typeof attempt.catch === "function") {
        attempt.catch(() => {
          // browsers may block autoplay, the native controls still work
        });
      }
    };
    if (video.readyState >= 1) {
      startPlayback();
    } else {
      pendingSeek = startPlayback;
      video.addEventListener("loadedmetadata", startPlayback, { once: true });
    }
  }

  function resetProgressView(fileName) {
    for (const child of [...progressSteps.children]) {
      if (child !== uploadStep) {
        child.remove();
      }
    }
    analysisStepEls.clear();
    activeAnalysisKey = null;
    uploadStep.dataset.state = "active";
    uploadPercent.textContent = "0%";
    uploadFile.textContent = fileName;
    uploadBar.classList.add("indeterminate");
    uploadBar.setAttribute("aria-valuenow", "0");
    uploadFill.style.width = "0%";
    processingJob.textContent = "";
  }

  function setUploadProgress(fraction) {
    const progress = Number.isFinite(fraction) ? clamp(fraction, 0, 1) : 0;
    const percent = Math.round(progress * 100);
    uploadBar.classList.remove("indeterminate");
    uploadFill.style.width = `${percent}%`;
    uploadBar.setAttribute("aria-valuenow", String(percent));
    uploadPercent.textContent = `${percent}%`;
  }

  function finishUploadStep() {
    setUploadProgress(1);
    uploadStep.dataset.state = "done";
    uploadPercent.textContent = "100%";
  }

  function createAnalysisStep(definition) {
    const item = document.createElement("li");
    item.className = "progress-step";
    item.dataset.state = "active";

    const head = document.createElement("div");
    head.className = "step-head";
    const icon = document.createElement("span");
    icon.className = "step-icon";
    icon.setAttribute("aria-hidden", "true");
    const name = document.createElement("span");
    name.className = "step-name";
    name.textContent = definition.label;
    const value = document.createElement("span");
    value.className = "step-value";
    value.textContent = "0%";
    head.append(icon, name, value);

    const track = document.createElement("div");
    track.className = "progress-track";
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", `${definition.label} progress`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", "0");
    const fill = document.createElement("div");
    fill.className = "progress-fill";
    track.append(fill);

    item.append(head, track);
    progressSteps.append(item);
    const entry = { item, value, track, fill };
    analysisStepEls.set(definition.key, entry);
    return entry;
  }

  function finishAnalysisStep(entry) {
    entry.item.dataset.state = "done";
    entry.value.textContent = "";
    entry.track.hidden = true;
  }

  function advanceAnalysisSteps(rawStage, progress) {
    const stage = typeof rawStage === "string" ? rawStage.trim() : "";
    const mappedKey = STAGE_TO_STEP.get(stage);
    const fallbackKey = activeAnalysisKey ?? "prepare";
    const targetKey = mappedKey ?? fallbackKey;
    const targetIndex = ANALYSIS_STEPS.findIndex((step) => step.key === targetKey);
    if (targetIndex < 0) {
      return;
    }
    for (let index = 0; index <= targetIndex; index += 1) {
      const definition = ANALYSIS_STEPS[index];
      if (!definition) {
        continue;
      }
      const existing = analysisStepEls.get(definition.key);
      if (index < targetIndex) {
        const entry = existing ?? createAnalysisStep(definition);
        if (entry.item.dataset.state !== "done") {
          finishAnalysisStep(entry);
        }
        continue;
      }
      const entry = existing ?? createAnalysisStep(definition);
      const percent = Math.round(clamp(progress, 0, 1) * 100);
      entry.item.dataset.state = "active";
      entry.track.hidden = false;
      entry.value.textContent = `${percent}%`;
      entry.fill.style.width = `${percent}%`;
      entry.track.setAttribute("aria-valuenow", String(percent));
      if (activeAnalysisKey !== definition.key) {
        activeAnalysisKey = definition.key;
        announce(`${definition.label}.`);
      }
    }
  }

  function renderProcessing(job) {
    const rawProgress = Number(job.progress);
    const progress = Number.isFinite(rawProgress) ? clamp(rawProgress, 0, 1) : 0;
    const stage = typeof job.stage === "string" ? job.stage.trim() : "";
    if (stage === "done") {
      return;
    }
    advanceAnalysisSteps(stage, progress);
  }

  function resetDoneView() {
    clearPendingSeek();
    video.pause();
    video.removeAttribute("src");
    video.load();
    videoError.hidden = true;
    videoError.textContent = "";
    repList.replaceChildren();
    noReps.hidden = true;
    selectedRepButton = null;
    resultSummary.textContent = "";
    resultStrengths.replaceChildren();
    resultIssues.replaceChildren();
    resultMeta.textContent = "";
    detectedExercise.textContent = "";
    detectedExercise.hidden = true;
    rankTitleEl.textContent = "";
    scoreNumber.textContent = "0";
    scoreRing.style.setProperty("--score-pct", "0%");
    scoreCard.removeAttribute("data-tier");
    resetConfetti();
  }

  function renderStringList(listElement, items, emptyMessage) {
    listElement.replaceChildren();
    const cleaned = Array.isArray(items)
      ? items.filter((item) => typeof item === "string" && item.trim().length > 0)
      : [];
    if (cleaned.length === 0) {
      const emptyItem = document.createElement("li");
      emptyItem.className = "empty-item";
      emptyItem.textContent = emptyMessage;
      listElement.append(emptyItem);
      return;
    }
    for (const item of cleaned) {
      const listItem = document.createElement("li");
      listItem.textContent = item;
      listElement.append(listItem);
    }
  }

  function selectRep(rep, button) {
    if (selectedRepButton && selectedRepButton !== button) {
      selectedRepButton.setAttribute("aria-pressed", "false");
    }
    selectedRepButton = button;
    button.setAttribute("aria-pressed", "true");
    const score = normalizeScore(rep.score);
    seekVideo(Number(rep.start_s));
    playRepBeep(score);
    if (score >= 95) {
      launchConfetti(button);
    }
  }

  function buildRepItem(rep, position) {
    const listItem = document.createElement("li");
    listItem.className = "rep-item";

    const button = document.createElement("button");
    button.type = "button";
    button.className = "rep-row";
    button.setAttribute("aria-pressed", "false");

    const number = document.createElement("span");
    number.className = "rep-number";
    const numericIndex = Number(rep.index);
    const repNumber = Number.isFinite(numericIndex) ? numericIndex + 1 : position + 1;
    number.textContent = `Rep ${repNumber}`;

    const time = document.createElement("span");
    time.className = "rep-time";
    const startSeconds = Number(rep.start_s);
    const endSeconds = Number(rep.end_s);
    if (Number.isFinite(startSeconds) && Number.isFinite(endSeconds)) {
      time.textContent = `${formatTime(startSeconds)} – ${formatTime(endSeconds)}`;
    } else {
      const fallbackSeconds = Number.isFinite(startSeconds)
        ? startSeconds
        : Number(rep.timestamp_s);
      time.textContent = formatTime(fallbackSeconds);
    }

    const score = normalizeScore(rep.score);
    const badge = document.createElement("span");
    badge.className = "rep-badge";
    badge.dataset.tier = tierForScore(score);
    badge.textContent = String(score);

    const issues = document.createElement("span");
    issues.className = "rep-issues";
    const repIssues = Array.isArray(rep.issues)
      ? rep.issues.filter((issue) => typeof issue === "string" && issue.trim().length > 0)
      : [];
    if (repIssues.length === 0) {
      const clear = document.createElement("span");
      clear.className = "rep-issue rep-issue-clear";
      clear.textContent = "No issues flagged";
      issues.append(clear);
    } else {
      for (const issue of repIssues) {
        const chip = document.createElement("span");
        chip.className = "rep-issue";
        chip.textContent = issue;
        issues.append(chip);
      }
    }

    button.append(number, time, badge, issues);
    button.addEventListener("click", () => {
      selectRep(rep, button);
    });
    listItem.append(button);
    return listItem;
  }

  function renderDetectedExercise(job) {
    const detected =
      typeof job.detected_exercise === "string" ? job.detected_exercise.trim() : "";
    if (!detected) {
      detectedExercise.textContent = "";
      detectedExercise.hidden = true;
      return;
    }
    const label = EXERCISE_LABELS[detected] ?? detected;
    const confidence = Number(job.detection_confidence);
    let text = `Detected: ${label}`;
    if (job.detection_confidence !== null && Number.isFinite(confidence)) {
      const percent = Math.round(clamp(confidence, 0, 1) * 100);
      text = `Detected: ${label} (${percent}% sure)`;
    }
    detectedExercise.textContent = text;
    detectedExercise.hidden = false;
  }

  function renderDone(job, fallbackJobId) {
    const result = job.result;
    if (!result) {
      showFailed("The job finished without a result.");
      return;
    }
    const overlayJobId =
      typeof job.job_id === "string" && job.job_id.length > 0 ? job.job_id : fallbackJobId;
    if (!overlayJobId) {
      showFailed("The job response was missing an id.");
      return;
    }

    const score = normalizeScore(result.score);
    const rank = rankTitle(score);
    scoreCard.dataset.tier = tierForScore(score);
    scoreRing.style.setProperty("--score-pct", `${score}%`);
    scoreNumber.textContent = String(score);
    rankTitleEl.textContent = rank;

    const overrideExercise =
      typeof job.exercise === "string" && job.exercise.trim() ? job.exercise.trim() : "";
    const detectedName =
      typeof job.detected_exercise === "string" && job.detected_exercise.trim()
        ? job.detected_exercise.trim()
        : "";
    const rawExercise = overrideExercise || detectedName;
    const exerciseLabel = EXERCISE_LABELS[rawExercise] ?? (rawExercise || "Workout");
    const reps = Array.isArray(result.reps) ? result.reps : [];
    const repWord = reps.length === 1 ? "rep" : "reps";
    resultMeta.textContent = `${exerciseLabel} · ${reps.length} ${repWord}`;
    renderDetectedExercise(job);

    resultSummary.textContent =
      typeof result.summary === "string" && result.summary.trim()
        ? result.summary.trim()
        : "No summary was provided.";
    renderStringList(resultStrengths, result.strengths, "No strengths listed.");
    renderStringList(resultIssues, result.issues, "No issues listed.");

    repList.replaceChildren();
    selectedRepButton = null;
    for (const [position, rep] of reps.entries()) {
      if (isRecord(rep)) {
        repList.append(buildRepItem(rep, position));
      }
    }
    noReps.hidden = repList.childElementCount > 0;

    clearPendingSeek();
    videoError.hidden = true;
    videoError.textContent = "";
    video.src = `/api/jobs/${encodeURIComponent(overlayJobId)}/overlay`;
    video.load();

    showState("done");
    announce(`Results ready. Score ${score} out of 100, rank ${rank}.`);
  }

  function showFailed(message) {
    failedMessage.textContent = message;
    showState("failed");
  }

  function resetToIdle(options) {
    activeToken += 1;
    resetDoneView();
    setFormBusy(false);
    clearFormError();
    if (options.clearForm) {
      form.reset();
      setFileDisplay();
    }
    showState("idle");
  }

  async function pollJob(jobId, token) {
    while (token === activeToken) {
      const job = await getJob(jobId);
      if (token !== activeToken) {
        return;
      }
      if (job.status === "failed") {
        const message =
          typeof job.error === "string" && job.error.trim()
            ? job.error.trim()
            : "Processing failed. Please try again.";
        showFailed(message);
        return;
      }
      if (job.status === "done") {
        renderDone(job, jobId);
        return;
      }
      if (job.status !== "queued" && job.status !== "processing") {
        showFailed("The job returned an unexpected status.");
        return;
      }
      renderProcessing(job);
      await sleep(POLL_INTERVAL_MS);
    }
  }

  async function startJob(file) {
    const token = ++activeToken;
    clearFormError();
    resetDoneView();
    setFormBusy(true);
    resetProgressView(file.name);
    showState("progress");
    announce("Uploading video.");
    try {
      const { job_id: jobId } = await uploadVideo(file, (fraction) => {
        if (token === activeToken) {
          setUploadProgress(fraction);
        }
      });
      if (token !== activeToken) {
        return;
      }
      finishUploadStep();
      processingJob.textContent = `Job ID: ${jobId}`;
      advanceAnalysisSteps("queued", 0);
      announce("Upload complete. Analyzing video.");
      await pollJob(jobId, token);
    } catch (error) {
      if (token !== activeToken) {
        return;
      }
      showFailed(errorToMessage(error));
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    clearFormError();
    const file = fileInput.files && fileInput.files.length > 0 ? fileInput.files[0] : null;
    if (!file) {
      showFormError("Choose a video file to grade.");
      fileInput.focus();
      return;
    }
    void startJob(file);
  });

  fileInput.addEventListener("change", () => {
    setFileDisplay();
    if (fileInput.files && fileInput.files.length > 0) {
      clearFormError();
    }
  });

  for (const type of ["dragenter", "dragover"]) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      if (!fileInput.disabled) {
        dropzone.classList.add("is-dragging");
      }
    });
  }

  dropzone.addEventListener("dragleave", (event) => {
    if (event.relatedTarget instanceof Node && dropzone.contains(event.relatedTarget)) {
      return;
    }
    dropzone.classList.remove("is-dragging");
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragging");
    if (fileInput.disabled) {
      return;
    }
    const dropped = event.dataTransfer && event.dataTransfer.files;
    if (!dropped || dropped.length === 0) {
      return;
    }
    const transfer = new DataTransfer();
    transfer.items.add(dropped[0]);
    fileInput.files = transfer.files;
    fileInput.dispatchEvent(new Event("change", { bubbles: true }));
  });

  newVideoBtn.addEventListener("click", () => {
    resetToIdle({ clearForm: true });
  });

  retryBtn.addEventListener("click", () => {
    resetToIdle({ clearForm: false });
  });

  video.addEventListener("error", () => {
    if (!video.getAttribute("src")) {
      return;
    }
    videoError.textContent =
      "The overlay video could not be loaded. The scores below are still available.";
    videoError.hidden = false;
  });

  video.addEventListener("loadedmetadata", () => {
    videoError.hidden = true;
    videoError.textContent = "";
  });
}

if (typeof document !== "undefined") {
  init();
}
