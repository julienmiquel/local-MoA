/**
 * Diffusion Gemma Live Web App Controller
 * Handles SSE live streaming, canvas token unmasking, timeline scrubbing & playback.
 */

document.addEventListener('DOMContentLoaded', () => {
  // DOM Elements
  const promptInput = document.getElementById('prompt-input');
  const promptCharCount = document.getElementById('prompt-char-count');
  const presetContainer = document.getElementById('preset-container');

  const sliderSteps = document.getElementById('slider-steps');
  const valSteps = document.getElementById('val-steps');
  const sliderTokens = document.getElementById('slider-tokens');
  const valTokens = document.getElementById('val-tokens');
  const sliderTemp = document.getElementById('slider-temp');
  const valTemp = document.getElementById('val-temp');

  const btnGenerate = document.getElementById('btn-generate');
  const btnGenerateText = document.getElementById('btn-generate-text');
  const btnGenerateIcon = document.getElementById('btn-generate-icon');
  const btnStop = document.getElementById('btn-stop');

  const badgeStatus = document.getElementById('badge-status');
  const statusText = document.getElementById('status-text');
  const statusIndicator = document.getElementById('status-indicator');

  const displayStep = document.getElementById('display-step');
  const displayTotalSteps = document.getElementById('display-total-steps');
  const progressUnmasked = document.getElementById('progress-unmasked');
  const progressPct = document.getElementById('progress-pct');
  const progressFill = document.getElementById('progress-fill');

  const canvasContainer = document.getElementById('canvas-container');
  const canvasText = document.getElementById('canvas-text');
  const matrixContainer = document.getElementById('matrix-container');
  const tabDecoded = document.getElementById('tab-decoded');
  const tabMatrix = document.getElementById('tab-matrix');

  const metricTime = document.getElementById('metric-time');
  const metricSpeed = document.getElementById('metric-speed');
  const metricTps = document.getElementById('metric-tps');
  const metricState = document.getElementById('metric-state');

  const btnPlayPause = document.getElementById('btn-play-pause');
  const btnStepPrev = document.getElementById('btn-step-prev');
  const btnStepNext = document.getElementById('btn-step-next');
  const timelineSlider = document.getElementById('timeline-slider');
  const timelineBadge = document.getElementById('timeline-badge');
  const speedSelect = document.getElementById('speed-select');

  const btnCopy = document.getElementById('btn-copy');
  const toastContainer = document.getElementById('toast-container');

  // State
  let eventSource = null;
  let isGenerating = false;
  let isPlaying = false;
  let playInterval = null;
  let startTime = 0;
  let timerInterval = null;
  let stepHistory = []; // Array of step objects
  let currentViewMode = 'decoded'; // 'decoded' | 'matrix'
  let activeStepIndex = 0;

  // Initialize UI Values
  function updateCharCount() {
    promptCharCount.textContent = `${promptInput.value.length} car.`;
  }
  promptInput.addEventListener('input', updateCharCount);
  updateCharCount();

  sliderSteps.addEventListener('input', () => {
    valSteps.textContent = `${sliderSteps.value} étapes`;
    timelineSlider.max = sliderSteps.value;
    displayTotalSteps.textContent = `/ ${sliderSteps.value}`;
  });

  sliderTokens.addEventListener('input', () => {
    valTokens.textContent = `${sliderTokens.value} tokens`;
  });

  sliderTemp.addEventListener('input', () => {
    valTemp.textContent = parseFloat(sliderTemp.value).toFixed(2);
  });

  // Presets
  presetContainer.addEventListener('click', (e) => {
    if (e.target.classList.contains('preset-btn')) {
      const p = e.target.getAttribute('data-prompt');
      if (p) {
        promptInput.value = p;
        updateCharCount();
        showToast('Prompt appliqué ✨');
      }
    }
  });

  // View Tabs
  tabDecoded.addEventListener('click', () => {
    currentViewMode = 'decoded';
    tabDecoded.classList.add('active');
    tabMatrix.classList.remove('active');
    canvasText.style.display = 'block';
    matrixContainer.style.display = 'none';
    renderCurrentStep();
  });

  tabMatrix.addEventListener('click', () => {
    currentViewMode = 'matrix';
    tabMatrix.classList.add('active');
    tabDecoded.classList.remove('active');
    canvasText.style.display = 'none';
    matrixContainer.style.display = 'flex';
    renderCurrentStep();
  });

  // Toast Notification Helper
  function showToast(msg, icon = '✨') {
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.innerHTML = `<span>${icon}</span> <span>${msg}</span>`;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      setTimeout(() => toast.remove(), 300);
    }, 3000);
  }

  // Set Status Badge
  function setStatus(state, text) {
    statusText.textContent = text;
    metricState.textContent = text;
    if (state === 'idle') {
      badgeStatus.style.borderColor = 'rgba(0, 242, 169, 0.3)';
      statusIndicator.style.background = 'var(--accent-emerald)';
      metricState.style.color = 'var(--accent-emerald)';
    } else if (state === 'running') {
      badgeStatus.style.borderColor = 'rgba(0, 242, 254, 0.5)';
      statusIndicator.style.background = 'var(--accent-cyan)';
      metricState.style.color = 'var(--accent-cyan)';
    } else if (state === 'done') {
      badgeStatus.style.borderColor = 'rgba(79, 172, 254, 0.5)';
      statusIndicator.style.background = 'var(--accent-blue)';
      metricState.style.color = 'var(--accent-blue)';
    } else if (state === 'error') {
      badgeStatus.style.borderColor = 'rgba(255, 75, 114, 0.5)';
      statusIndicator.style.background = 'var(--accent-rose)';
      metricState.style.color = 'var(--accent-rose)';
    }
  }

  // Render Step Content
  function renderStep(data, isLive = false) {
    if (!data) return;

    displayStep.textContent = data.step;
    displayTotalSteps.textContent = `/ ${data.total_steps || sliderSteps.value}`;

    const pct = data.pct !== undefined ? data.pct : (data.step / (data.total_steps || 1)) * 100;
    progressPct.textContent = `${pct.toFixed(1)}%`;
    progressFill.style.width = `${pct}%`;

    const unmasked = data.unmasked || 0;
    const total = data.total_tokens || sliderTokens.value;
    progressUnmasked.textContent = `${unmasked} / ${total} tokens démasqués`;

    timelineSlider.value = data.step;
    timelineBadge.textContent = `${data.step} / ${data.total_steps || sliderSteps.value}`;

    if (currentViewMode === 'decoded') {
      const text = data.decoded_text || '';
      // Format text into lines with highlighted tokens
      canvasText.innerHTML = formatDecodedText(text, isLive);
    } else {
      const raw = data.raw_tokens || '';
      matrixContainer.innerHTML = formatMatrixTokens(raw);
    }
  }

  function formatDecodedText(text, isLive) {
    if (!text.trim()) {
      return '<span class="token-masked">Canevas initialement masqué...</span>';
    }
    const lines = text.split('\n');
    return lines.map(line => {
      const words = line.split(' ');
      const formattedWords = words.map(w => {
        if (!w) return '';
        if (w.includes('·') || w.includes('[MASK]')) {
          return `<span class="token-item token-masked">${escapeHtml(w)}</span>`;
        }
        return `<span class="token-item token-unmasked ${isLive ? 'token-newly-unmasked' : ''}">${escapeHtml(w)}</span>`;
      }).join(' ');
      return `<div>${formattedWords}</div>`;
    }).join('');
  }

  function formatMatrixTokens(raw) {
    if (!raw.trim()) return '';
    const tokens = raw.split(/\s+/).filter(Boolean);
    return tokens.map(tok => {
      const isMask = tok === '[MASK]' || tok.includes('·');
      return `<div class="matrix-token ${isMask ? 'is-mask' : 'is-word'}">${escapeHtml(tok)}</div>`;
    }).join('');
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function renderCurrentStep() {
    if (stepHistory.length > 0 && stepHistory[activeStepIndex]) {
      renderStep(stepHistory[activeStepIndex], false);
    }
  }

  // Start Live Generation
  function startGeneration() {
    const prompt = promptInput.value.trim();
    if (!prompt) {
      showToast('Veuillez entrer un prompt', '⚠️');
      return;
    }

    if (isGenerating) {
      stopGeneration();
    }

    isGenerating = true;
    stepHistory = [];
    activeStepIndex = 0;
    startTime = performance.now();

    // UI Updates
    btnGenerate.style.display = 'none';
    btnStop.style.display = 'inline-flex';
    setStatus('running', '⚡ Inférence neuronale Metal MPS...');
    canvasText.innerHTML = '<span class="token-masked">Exécution réelle du modèle Diffusion Gemma 26B-A4B sur Apple Silicon Metal MPS...</span>';

    // Start Timer
    clearInterval(timerInterval);
    timerInterval = setInterval(() => {
      const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(2);
      metricTime.textContent = `${elapsedSec} s`;
    }, 50);

    const steps = sliderSteps.value;
    const tokens = sliderTokens.value;
    const temp = sliderTemp.value;

    const streamUrl = `/api/stream?prompt=${encodeURIComponent(prompt)}&steps=${steps}&tokens=${tokens}&temp=${temp}`;

    eventSource = new EventSource(streamUrl);

    eventSource.addEventListener('init', (e) => {
      const initData = JSON.parse(e.data);
      timelineSlider.max = initData.total_steps;
      displayTotalSteps.textContent = `/ ${initData.total_steps}`;
      showToast('Diffusion initialisée', '🚀');
    });

    eventSource.addEventListener('step', (e) => {
      const stepData = JSON.parse(e.data);
      stepHistory.push(stepData);
      activeStepIndex = stepHistory.length - 1;

      renderStep(stepData, true);

      // Speed metrics
      const elapsed = (performance.now() - startTime) / 1000;
      if (stepData.step > 0) {
        const msPerStep = ((elapsed / stepData.step) * 1000).toFixed(0);
        metricSpeed.textContent = `${msPerStep} ms/étape`;
        const tps = (stepData.unmasked / Math.max(0.1, elapsed)).toFixed(1);
        metricTps.textContent = `${tps} tok/s`;
      }
    });

    eventSource.addEventListener('complete', (e) => {
      const compData = JSON.parse(e.data);
      finishGeneration(compData);
    });

    eventSource.addEventListener('error', (e) => {
      console.warn('SSE stream notice/closed', e);
      if (isGenerating) {
        finishGeneration({ final_text: stepHistory.length ? stepHistory[stepHistory.length - 1].decoded_text : '' });
      }
    });
  }

  function finishGeneration(compData) {
    isGenerating = false;
    clearInterval(timerInterval);
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }

    btnGenerate.style.display = 'inline-flex';
    btnStop.style.display = 'none';
    setStatus('done', 'Convergence atteinte');

    if (stepHistory.length > 0) {
      activeStepIndex = stepHistory.length - 1;
      renderCurrentStep();
    }

    showToast('Poème généré avec succès ! 🌟');
  }

  function stopGeneration() {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    isGenerating = false;
    clearInterval(timerInterval);
    btnGenerate.style.display = 'inline-flex';
    btnStop.style.display = 'none';
    setStatus('idle', 'Arrêté');
    showToast('Génération interrompue', '⏹️');
  }

  // Play / Pause Replay Loop
  function togglePlayPause() {
    if (stepHistory.length === 0) {
      showToast('Aucune étape à rejouer', 'ℹ️');
      return;
    }

    if (isPlaying) {
      pausePlayback();
    } else {
      startPlayback();
    }
  }

  function startPlayback() {
    isPlaying = true;
    btnPlayPause.textContent = '⏸️';
    const speed = parseFloat(speedSelect.value) || 1.0;
    const intervalMs = Math.max(50, 400 / speed);

    clearInterval(playInterval);
    playInterval = setInterval(() => {
      activeStepIndex++;
      if (activeStepIndex >= stepHistory.length) {
        activeStepIndex = 0; // Loop or stop
      }
      renderCurrentStep();
    }, intervalMs);
  }

  function pausePlayback() {
    isPlaying = false;
    btnPlayPause.textContent = '▶️';
    clearInterval(playInterval);
  }

  // Timeline Slider Scrubbing
  timelineSlider.addEventListener('input', () => {
    if (isPlaying) pausePlayback();
    const stepTarget = parseInt(timelineSlider.value, 10);
    const foundIdx = stepHistory.findIndex(s => s.step === stepTarget);
    if (foundIdx !== -1) {
      activeStepIndex = foundIdx;
      renderCurrentStep();
    } else if (stepHistory.length > 0) {
      activeStepIndex = Math.min(stepTarget, stepHistory.length - 1);
      renderCurrentStep();
    }
  });

  btnStepPrev.addEventListener('click', () => {
    if (isPlaying) pausePlayback();
    if (activeStepIndex > 0) {
      activeStepIndex--;
      renderCurrentStep();
    }
  });

  btnStepNext.addEventListener('click', () => {
    if (isPlaying) pausePlayback();
    if (activeStepIndex < stepHistory.length - 1) {
      activeStepIndex++;
      renderCurrentStep();
    }
  });

  speedSelect.addEventListener('change', () => {
    if (isPlaying) {
      startPlayback(); // restart with new speed
    }
  });

  // Copy to Clipboard
  btnCopy.addEventListener('click', () => {
    const text = canvasText.innerText;
    if (!text || text.includes('Cliquez sur')) {
      showToast('Rien à copier', '⚠️');
      return;
    }
    navigator.clipboard.writeText(text).then(() => {
      showToast('Texte copié dans le presse-papier ! 📋');
    }).catch(() => {
      showToast('Échec de la copie', '❌');
    });
  });

  // Keyboard Shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlayPause();
    } else if (e.code === 'ArrowLeft') {
      btnStepPrev.click();
    } else if (e.code === 'ArrowRight') {
      btnStepNext.click();
    }
  });

  // Event Listeners for Buttons
  btnGenerate.addEventListener('click', startGeneration);
  btnStop.addEventListener('click', stopGeneration);
  btnPlayPause.addEventListener('click', togglePlayPause);

  // Initial Check: Load existing steps from server if available
  fetch('/api/latest')
    .then(r => r.json())
    .then(data => {
      if (data && data.steps && data.steps.length > 0) {
        stepHistory = data.steps;
        activeStepIndex = stepHistory.length - 1;
        sliderSteps.value = data.total_steps || 32;
        valSteps.textContent = `${sliderSteps.value} étapes`;
        timelineSlider.max = sliderSteps.value;
        renderCurrentStep();
        setStatus('idle', 'Dernière génération chargée');
      }
    })
    .catch(() => {});
});
