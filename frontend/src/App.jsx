import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import DataCollection from './DataCollection.jsx';
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
import {
  Activity,
  AudioLines,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Clock3,
  CloudDownload,
  FileAudio,
  FileJson,
  FileUp,
  Headphones,
  Link2,
  ListMusic,
  LoaderCircle,
  Mic2,
  MoreHorizontal,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Scissors,
  Search,
  Settings2,
  ShieldCheck,
  Trash2,
  UploadCloud,
  Users,
  Waves,
  X,
  Youtube,
} from 'lucide-react';

/**
 * API configuration and application constants.
 *
 * API_URL stores the backend address used by the React
 * application to communicate with the FastAPI server.
 */
const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

/**
 * Defines the available speakers and their visual properties.
 * Each speaker has an ID, short label, color, and background tint.
 */
const SPEAKERS = [
  { id: 'Speaker A', short: 'A', color: '#5B7CFA', tint: '#EEF2FF' },
  { id: 'Speaker B', short: 'B', color: '#12A889', tint: '#E8F8F3' },
  { id: 'Speaker C', short: 'C', color: '#D58A35', tint: '#FFF4E7' },
  { id: 'Speaker D', short: 'D', color: '#A06BE0', tint: '#F5EEFF' },
];
/**
 * Defines the annotation tasks supported by the application.
 * Each task contains a unique value, display label, and description.
 */
const ANNOTATION_TASKS = [
  { value: 'speaker_diarization', label: 'Speaker diarization', hint: 'Mark speech segments and assign each segment to a speaker.' },
  { value: 'speaker_change_detection', label: 'Speaker change detection', hint: 'Mark the transition window and identify the previous and next speaker.' },
  { value: 'voice_activity_detection', label: 'Voice activity detection (VAD)', hint: 'Mark regions as speech or non-speech.' },
  { value: 'transcription', label: 'Transcription', hint: 'Select a speech region and enter the spoken words.' },
  { value: 'emotion', label: 'Emotion annotation', hint: 'Label the emotion conveyed within the selected region.' },
  { value: 'overlap_speech', label: 'Overlapping speech', hint: 'Mark regions where two speakers speak at the same time.' },
  { value: 'sound_events', label: 'Non-speech sound events', hint: 'Label laughter, coughs, music, noise and other vocal events.' },
];

/**
 * Predefined labels used for emotion and non-speech sound annotations.
 */
const EMOTION_OPTIONS = ['Neutral', 'Happy', 'Sad', 'Angry', 'Fearful', 'Surprised', 'Disgusted', 'Frustrated'];
const SOUND_EVENT_OPTIONS = ['Laughter', 'Cough', 'Sigh', 'Crying', 'Music', 'Applause', 'Background noise', 'Other'];
/**
 * Returns a readable label for an annotation based on its task type.
 */
function getAnnotationLabel(item) {
  if (item.task === 'speaker_change_detection') return `${item.from_speaker} → ${item.to_speaker}`;
  if (item.task === 'overlap_speech') return (item.speakers || []).join(' + ');
  if (item.task === 'transcription') return item.text || 'Transcription';
  return item.label || item.speaker || '—';
}

/**
 * Finds the display name associated with an annotation task.
 */
function getTaskLabel(value) {
  return ANNOTATION_TASKS.find((task) => task.value === value)?.label || 'Speaker diarization';
}

/**
 * Converts a time value in seconds into HH:MM:SS format.
 */
function formatTime(value = 0) {
  const seconds = Math.max(0, Math.floor(value));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const remaining = seconds % 60;

  return [hours, minutes, remaining]
    .map((part) => String(part).padStart(2, '0'))
    .join(':');
}

/**
 * Converts a duration in seconds into a readable hour or minute value.
 */
function formatDuration(value = 0) {
  if (value >= 3600) return `${(value / 3600).toFixed(1)} hr`;
  return `${Math.round(value / 60)} min`;
}

/**
 * Extracts a useful error message from a failed API response.
 */
async function readApiError(response) {
  try {
    const body = await response.json();
    return body.detail || body.message || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}
/**
 * WaveformEditor Component
 *
 * Displays an audio waveform using WaveSurfer.js.
 * Allows users to:
 * - Play and pause the audio.
 * - Select audio regions by dragging.
 * - Adjust selected region boundaries.
 * - Preview selected audio segments.
 * - Display previously saved annotations on the waveform.
 *
 * @param {Object} props - Component properties.
 * @param {Object} props.audio - Current audio file information.
 * @param {number} props.chunkIndex - Index of the active audio section.
 * @param {number} props.chunkStart - Start time of the section.
 * @param {number} props.chunkEnd - End time of the section.
 * @param {Array} props.annotations - Existing annotation records.
 * @param {Function} props.onSelection - Callback for selection changes.
 */


function WaveformEditor({
  audio,
  chunkIndex,
  chunkStart,
  chunkEnd,
  annotations,
  onSelection,
}) {
  const containerRef = useRef(null);
  const waveRef = useRef(null);
  const regionsRef = useRef(null);
  const draftRef = useRef(null);
  const annotationsRef = useRef(annotations);
  const selectionCallbackRef = useRef(onSelection);

  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [playhead, setPlayhead] = useState(0);
  const [waveDuration, setWaveDuration] = useState(chunkEnd - chunkStart);
  const [localSelection, setLocalSelection] = useState(null);

  annotationsRef.current = annotations;
  selectionCallbackRef.current = onSelection;

  useEffect(() => {
    if (!containerRef.current || !audio) return undefined;

    setReady(false);
    setPlaying(false);
    setPlayhead(0);
    setLocalSelection(null);
    draftRef.current = null;

    const regions = RegionsPlugin.create();

    const wave = WaveSurfer.create({
      container: containerRef.current,
      height: 164,
      waveColor: '#CBD5E5',
      progressColor: '#7189F7',
      cursorColor: '#3858DE',
      cursorWidth: 2,
      barWidth: 2,
      barGap: 2,
      barRadius: 3,
      normalize: true,
      minPxPerSec: 0,
      autoScroll: true,
      autoCenter: true,
      dragToSeek: false,
      interact: true,
      plugins: [regions],
    });

    waveRef.current = wave;
    regionsRef.current = regions;

    regions.enableDragSelection({
      color: 'rgba(78, 105, 230, 0.20)',
      drag: true,
      resize: true,
    });

    const publishDraftSelection = (region) => {
      if (String(region.id).startsWith('saved-')) return;

      if (draftRef.current && draftRef.current.id !== region.id) {
        draftRef.current.remove();
      }

      draftRef.current = region;

      const next = {
        start: region.start,
        end: region.end,
      };

      setLocalSelection(next);
      selectionCallbackRef.current?.(next);
    };

    const onRegionCreated = (region) => publishDraftSelection(region);
    const onRegionUpdated = (region) => publishDraftSelection(region);

    const onReady = () => {
      setWaveDuration(wave.getDuration());
      setReady(true);
    };

    const onTime = (time) => setPlayhead(time);
    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    const onFinish = () => setPlaying(false);

    regions.on('region-created', onRegionCreated);
    regions.on('region-updated', onRegionUpdated);

    wave.on('ready', onReady);
    wave.on('timeupdate', onTime);
    wave.on('play', onPlay);
    wave.on('pause', onPause);
    wave.on('finish', onFinish);

    const mediaUrl = `${API_URL}/api/audio/${audio.id}/chunk/${chunkIndex}`;

    wave.load(mediaUrl).catch((loadError) => {
      if (loadError?.name !== 'AbortError') {
        console.error('WaveSurfer could not load this audio section:', loadError);
      }
    });

    return () => {
      try {
        wave.destroy();
      } catch {
        // Ignore teardown races.
      }

      waveRef.current = null;
      regionsRef.current = null;
    };
  }, [audio?.id, chunkIndex]);

  useEffect(() => {
    const regions = regionsRef.current;

    if (!ready || !regions) return;

    regions.clearRegions();
    draftRef.current = null;

    setLocalSelection(null);
    selectionCallbackRef.current?.(null);

    annotationsRef.current
      .filter((item) => item.end > chunkStart && item.start < chunkEnd)
      .forEach((item) => {
        const start = Math.max(item.start, chunkStart) - chunkStart;
        const end = Math.min(item.end, chunkEnd) - chunkStart;

        if (end <= start) return;

        const regionLabel = getAnnotationLabel(item);

        const safeRegionLabel =
          typeof regionLabel === 'string' && regionLabel.trim()
            ? regionLabel
            : getTaskLabel(item.task);

        const regionSpeakerId =
          item.speaker || item.speakers?.[0] || item.from_speaker;

        const speaker =
          SPEAKERS.find((entry) => entry.id === regionSpeakerId) || SPEAKERS[0];

        regions.addRegion({
          id: `saved-${item.id}`,
          start,
          end,
          color: `${speaker.color}35`,
          drag: false,
          resize: false,
          content: String(safeRegionLabel)
            .replace('Speaker ', 'Spk. ')
            .slice(0, 42),
        });
      });
  }, [ready, annotations, chunkStart, chunkEnd]);

  const togglePlayback = () => waveRef.current?.playPause();

  const playSelection = () => {
    if (!waveRef.current || !localSelection) return;

    waveRef.current.play(
      localSelection.start,
      localSelection.end
    );
  };

  return (
    <div className="wave-card">
      <div className="wave-topline">
        <div className="wave-legend">
          <span className="legend-dot legend-audio" />
          <span>Audio waveform</span>
          <span className="legend-dot legend-selected" />
          <span>Selected region</span>
        </div>

        <div className="wave-duration">
          <Clock3 size={14} />
          {formatTime(waveDuration)}
        </div>
      </div>

      <div className="wave-stage">
        {!ready && (
          <div className="wave-loading">
            <LoaderCircle className="spin" size={19} />
            Preparing section waveform…
          </div>
        )}

        <div
          ref={containerRef}
          className={`waveform ${ready ? 'waveform-ready' : 'waveform-pending'}`}
        />
      </div>

      <div className="wave-controls">
        <div className="playback-group">
          <button
            className="play-button"
            onClick={togglePlayback}
            disabled={!ready}
            aria-label={playing ? 'Pause' : 'Play'}
          >
            {playing ? (
              <Pause size={17} fill="currentColor" />
            ) : (
              <Play size={17} fill="currentColor" />
            )}
          </button>

          <span className="play-time">
            {formatTime(playhead)}
            <span> / {formatTime(waveDuration)}</span>
          </span>
        </div>

        <div className="selection-control">
          {localSelection ? (
            <>
              <span className="selection-readout">
                {formatTime(localSelection.start)} – {formatTime(localSelection.end)}
              </span>

              <button
                className="button button-soft button-small"
                onClick={playSelection}
              >
                <Play size={13} />
                Play selection
              </button>

              <button
                className="icon-button tiny"
                onClick={() => {
                  draftRef.current?.remove();
                  draftRef.current = null;
                  setLocalSelection(null);
                  onSelection(null);
                }}
                title="Clear selection"
              >
                <X size={15} />
              </button>
            </>
          ) : (
            <span className="helper-inline">
              <Scissors size={14} />
              Drag over the waveform to select a segment
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
/**
 * Main App Component
 *
 * Controls the Audio Annotation Studio interface.
 *
 * Responsibilities:
 * - Manage application navigation and state.
 * - Connect with the FastAPI backend.
 * - Import audio from YouTube or local files.
 * - Display and navigate audio sections.
 * - Manage annotation tasks and speaker labels.
 * - Add, search, and delete annotation segments.
 * - Export annotation data as JSON.
 */

function App() {
  // Application state: navigation, audio, annotation tasks, and UI status.

  const [apiOnline, setApiOnline] = useState(false);
  const [activePage, setActivePage] = useState('annotation');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const [annotationTask, setAnnotationTask] = useState('speaker_diarization');
  const [fromSpeaker, setFromSpeaker] = useState('Speaker A');
  const [toSpeaker, setToSpeaker] = useState('Speaker B');
  const [vadLabel, setVadLabel] = useState('Speech');
  const [emotionLabel, setEmotionLabel] = useState('Neutral');
  const [transcriptText, setTranscriptText] = useState('');
  const [overlapSpeaker, setOverlapSpeaker] = useState('Speaker B');
  const [soundEventLabel, setSoundEventLabel] = useState('Laughter');

  const [sourceMode, setSourceMode] = useState('youtube');
  const [youtubeUrl, setYoutubeUrl] = useState('');
  const [audio, setAudio] = useState(null);
  const [chunkIndex, setChunkIndex] = useState(0);
  const [annotations, setAnnotations] = useState([]);
  const [selectedSpeaker, setSelectedSpeaker] = useState('Speaker A');
  const [selection, setSelection] = useState(null);

  const [busy, setBusy] = useState(false);
  const [busyMessage, setBusyMessage] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [search, setSearch] = useState('');

  const fileInputRef = useRef(null);
// Check whether the backend API is available.
  useEffect(() => {
    fetch(`${API_URL}/api/health`)
      .then((response) => setApiOnline(response.ok))
      .catch(() => setApiOnline(false));
  }, []);

  const chunkStart = audio ? chunkIndex * audio.chunk_seconds : 0;

  const chunkEnd = audio
    ? Math.min(chunkStart + audio.chunk_seconds, audio.duration)
    : 0;

  const selectedDuration = selection
    ? Math.max(0, selection.end - selection.start)
    : 0;

  // Filter and sort annotations according to the search query.

  const visibleAnnotations = useMemo(() => {
    const query = search.trim().toLowerCase();

    return [...annotations]
      .sort((a, b) => a.start - b.start)
      .filter((item) =>
        !query ||
        [
          item.speaker,
          item.label,
          item.text,
          item.from_speaker,
          item.to_speaker,
          ...(item.speakers || []),
          getTaskLabel(item.task),
        ]
          .filter(Boolean)
          .join(' ')
          .toLowerCase()
          .includes(query) ||
        formatTime(item.start).includes(query) ||
        formatTime(item.end).includes(query)
      );
  }, [annotations, search]);
// Process a successful audio import response and update the workspace.
  const importResponse = useCallback(async (response) => {
    if (!response.ok) {
      throw new Error(await readApiError(response));
    }

    const result = await response.json();

    setAudio(result);
    setChunkIndex(0);
    setAnnotations([]);
    setSelection(null);
    setNotice(
      'Audio is ready. Select a region on the waveform to begin annotating.'
    );
    setError('');
  }, []);
// Import audio from a YouTube video using the backend API.
  const importYoutube = async (event) => {
    event?.preventDefault();

    if (!youtubeUrl.trim()) {
      return setError('Paste a YouTube video URL first.');
    }

    setBusy(true);
    setBusyMessage('Downloading and preparing audio…');
    setError('');
    setNotice('');

    try {
      await importResponse(
        await fetch(`${API_URL}/api/youtube`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: youtubeUrl.trim() }),
        })
      );
    } catch (err) {
      setError(err.message || 'YouTube import failed.');
    } finally {
      setBusy(false);
      setBusyMessage('');
    }
  };
// Upload a local audio file to the backend for processing.
  const importFile = async (file) => {
    if (!file) return;

    setBusy(true);
    setBusyMessage('Uploading and preparing audio…');
    setError('');
    setNotice('');

    try {
      const form = new FormData();
      form.append('file', file);

      await importResponse(
        await fetch(`${API_URL}/api/audio/upload`, {
          method: 'POST',
          body: form,
        })
      );
    } catch (err) {
      setError(err.message || 'File upload failed.');
    } finally {
      setBusy(false);
      setBusyMessage('');

      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };
// Update the active audio section and clear the previous selection.
  const onChunkChange = (nextIndex) => {
    setChunkIndex(nextIndex);
    setSelection(null);
  };
// Convert waveform-relative selection times into full-recording timestamps.
  const handleSelection = (local) => {
    if (!local || !audio) {
      setSelection(null);
      return;
    }

    setSelection({
      start: chunkStart + local.start,
      end: chunkStart + local.end,
    });
  };
// Create and store an annotation for the selected audio region.
  const addAnnotation = () => {
    if (!selection || selection.end <= selection.start) return;

    if (
      annotationTask === 'transcription' &&
      !transcriptText.trim()
    ) {
      return;
    }

    if (
      annotationTask === 'speaker_change_detection' &&
      fromSpeaker === toSpeaker
    ) {
      return;
    }

    const nextAnnotation = {
      id: crypto.randomUUID(),
      start: Number(selection.start.toFixed(3)),
      end: Number(selection.end.toFixed(3)),
      task: annotationTask,
    };

    if (annotationTask === 'speaker_diarization') {
      nextAnnotation.speaker = selectedSpeaker;
    }

    if (annotationTask === 'speaker_change_detection') {
      nextAnnotation.from_speaker = fromSpeaker;
      nextAnnotation.to_speaker = toSpeaker;
      nextAnnotation.label = 'Speaker transition';
    }

    if (annotationTask === 'voice_activity_detection') {
      nextAnnotation.label = vadLabel;
    }

    if (annotationTask === 'transcription') {
      nextAnnotation.text = transcriptText.trim();
      nextAnnotation.label = 'Transcription';
    }

    if (annotationTask === 'emotion') {
      nextAnnotation.label = emotionLabel;
    }

    if (annotationTask === 'overlap_speech') {
      nextAnnotation.speakers = [selectedSpeaker, overlapSpeaker];
      nextAnnotation.label = 'Overlapping speech';
    }

    if (annotationTask === 'sound_events') {
      nextAnnotation.label = soundEventLabel;
    }

    setAnnotations((previous) => [...previous, nextAnnotation]);
    setSelection(null);
    setTranscriptText('');
    setNotice(`${getTaskLabel(annotationTask)} annotation added.`);
  };
// Remove an annotation using its unique ID.
  const deleteAnnotation = (id) => {
    setAnnotations((previous) =>
      previous.filter((item) => item.id !== id)
    );
  };
// Prepare annotation records for JSON export.
  const exportData = useMemo(
    () => ({
      audio_file: audio?.filename || '',
      segments: [...annotations]
        .sort((a, b) => a.start - b.start)
        .map(({ id, ...segment }) => segment),
    }),
    [audio, annotations]
  );
// Generate and download the annotation data as a JSON file.
  const downloadJson = () => {
    const blob = new Blob(
      [JSON.stringify(exportData, null, 2)],
      { type: 'application/json' }
    );

    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');

    anchor.href = url;
    anchor.download = 'annotations.json';
    anchor.click();

    URL.revokeObjectURL(url);
  };
// Download the original audio file from the backend.

  const downloadAudio = () => {
    if (!audio?.id) return;

    const anchor = document.createElement('a');

    anchor.href = `${API_URL}/api/audio/${encodeURIComponent(audio.id)}/download`;
    anchor.style.display = 'none';

    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  };
// Navigate between audio sections.
  const setChunkByDelta = (delta) => {
    if (!audio) return;

    onChunkChange(
      Math.min(
        audio.chunk_count - 1,
        Math.max(0, chunkIndex + delta)
      )
    );
  };

  const activeSpeaker =
    SPEAKERS.find((item) => item.id === selectedSpeaker) || SPEAKERS[0];

  const activeTask =
    ANNOTATION_TASKS.find((item) => item.value === annotationTask) ||
    ANNOTATION_TASKS[0];

  const canAddAnnotation =
    Boolean(selection) &&
    (annotationTask !== 'transcription' || Boolean(transcriptText.trim())) &&
    (annotationTask !== 'speaker_change_detection' || fromSpeaker !== toSpeaker);
// Render the application layout and active workspace.
  return (
    <div className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      <aside className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''}`}>
        <div className="brand-lockup">
          <div className="brand-mark">
            <AudioLines size={21} />
          </div>

          <div>
            <div className="brand-name">
  Audio Annotation Studio
</div>
            <div className="brand-caption">DATA WORKSPACE</div>
          </div>
        </div>

        <div className="workspace-switcher">
          <div className="workspace-icon">
            <Activity size={17} />
          </div>

          <div className="workspace-copy">
            <strong>Speech datasets</strong>
            <span>Annotation project</span>
          </div>

          <ChevronDown size={15} className="muted-icon" />
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav className="side-nav">
          <button
            className={`nav-item ${activePage === 'collection' ? 'active' : ''}`}
            onClick={() => setActivePage('collection')}
          >
            <Mic2 size={17} />
            Data Collection
          </button>

          <button
            className={`nav-item ${activePage === 'annotation' ? 'active' : ''}`}
            onClick={() => setActivePage('annotation')}
          >
            <Waves size={17} />
            Annotation studio
          </button>

          <a className="nav-item" href="#segments">
            <ListMusic size={17} />
            Segments
            <span className="nav-count">{annotations.length}</span>
          </a>

          <a className="nav-item" href="#speakers">
            <Users size={17} />
            Speakers
          </a>
        </nav>

        <div className="sidebar-bottom">
          <div className="help-card">
            <div className="help-icon">
              <CircleHelp size={17} />
            </div>

            <strong>Need a hand?</strong>
            <p>Learn how to select segments and label speakers.</p>

            <a href="#guide">
              View quick guide <ChevronRight size={13} />
            </a>
          </div>

          <div className="profile-row">
            <div className="avatar">OA</div>

            <div className="profile-copy">
              <strong>Annotator</strong>
              <span>Local workspace</span>
            </div>

            <MoreHorizontal size={18} className="muted-icon" />
          </div>
        </div>
      </aside>

      <main className="main-area" id="workspace">
        <header className="topbar">
          <div className="topbar-leading">
            <button
              className="icon-button sidebar-toggle"
              onClick={() => setSidebarCollapsed((value) => !value)}
              title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {sidebarCollapsed ? (
                <ChevronRight size={17} />
              ) : (
                <ChevronLeft size={17} />
              )}
            </button>

            <div className="breadcrumbs">
              <span>Projects</span>
              <ChevronRight size={14} />
              <strong>Audio annotation</strong>
            </div>
          </div>

          <div className="topbar-actions">
            <div className={`api-status ${apiOnline ? 'online' : 'offline'}`}>
              <span />
              {apiOnline ? 'API connected' : 'API offline'}
            </div>

            <button
              className="button button-outline button-export"
              onClick={downloadJson}
              disabled={!audio}
            >
              <FileJson size={15} />
              Export JSON
            </button>
          </div>
        </header>
                <div className="content-wrap">
          {activePage === 'collection' ? (
            <DataCollection />
          ) : (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow">
                    <span className="eyebrow-line" />
                    DATA COLLECTION / DIARIZATION
                  </div>

<h1>Audio Annotation Studio</h1>

                  <p>
                    Turn long-form recordings into clean, speaker-labelled
                    training data.
                  </p>
                </div>

                <div className="heading-meta">
                  <div className="meta-icon">
                    <ShieldCheck size={18} />
                  </div>

                  <div>
                    <strong>Annotation workspace</strong>
                    <span>Changes stay in this session</span>
                  </div>
                </div>
              </section>

              {error && (
                <div className="alert alert-error">
                  <X size={17} />
                  <span>{error}</span>
                  <button onClick={() => setError('')}>
                    <X size={15} />
                  </button>
                </div>
              )}

              {notice && !error && (
                <div className="alert alert-success">
                  <Check size={16} />
                  <span>{notice}</span>
                  <button onClick={() => setNotice('')}>
                    <X size={15} />
                  </button>
                </div>
              )}

              {!audio ? (
                <section className="import-card">
                  <div className="section-heading import-heading">
                    <div>
                      <span className="step-pill">01</span>
                      <div>
                        <h2>Bring in your audio</h2>
                        <p>
                          Import a source recording to start a new annotation
                          session.
                        </p>
                      </div>
                    </div>

                    <span className="secure-note">
                      <ShieldCheck size={14} />
                      Processed locally
                    </span>
                  </div>

                  <div className="source-tabs">
                    <button
                      className={
                        sourceMode === 'youtube'
                          ? 'source-tab selected'
                          : 'source-tab'
                      }
                      onClick={() => setSourceMode('youtube')}
                    >
                      <Youtube size={17} />
                      YouTube URL
                    </button>

                    <button
                      className={
                        sourceMode === 'upload'
                          ? 'source-tab selected'
                          : 'source-tab'
                      }
                      onClick={() => setSourceMode('upload')}
                    >
                      <FileUp size={17} />
                      Upload from device
                    </button>
                  </div>

                  {sourceMode === 'youtube' ? (
                    <form
                      className="youtube-form"
                      onSubmit={importYoutube}
                    >
                      <label htmlFor="youtube-url">Video link</label>

                      <div className="input-action-row">
                        <div className="input-wrap">
                          <Link2 size={17} />

                          <input
                            id="youtube-url"
                            value={youtubeUrl}
                            onChange={(event) =>
                              setYoutubeUrl(event.target.value)
                            }
                            placeholder="https://www.youtube.com/watch?v=…"
                          />
                        </div>

                        <button
                          className="button button-primary"
                          type="submit"
                          disabled={busy || !apiOnline}
                        >
                          {busy ? (
                            <LoaderCircle size={16} className="spin" />
                          ) : (
                            <CloudDownload size={16} />
                          )}

                          {busy ? 'Importing…' : 'Import audio'}
                        </button>
                      </div>

                      <div className="field-hint">
                        Audio will be downloaded and converted to a lightweight
                        waveform format.
                      </div>
                    </form>
                  ) : (
                    <div
                      className="upload-zone"
                      onClick={() => fileInputRef.current?.click()}
                      onDragOver={(event) => event.preventDefault()}
                      onDrop={(event) => {
                        event.preventDefault();
                        importFile(event.dataTransfer.files?.[0]);
                      }}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter' || event.key === ' ') {
                          fileInputRef.current?.click();
                        }
                      }}
                    >
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".wav,.mp3,.m4a,.flac,.ogg,.webm,.opus"
                        hidden
                        onChange={(event) =>
                          importFile(event.target.files?.[0])
                        }
                      />

                      <div className="upload-icon">
                        <UploadCloud size={23} />
                      </div>

                      <strong>
                        Drop your audio file here, or{' '}
                        <span>browse files</span>
                      </strong>

                      <p>
                        WAV, MP3, M4A, FLAC, OGG · Long recordings supported
                      </p>
                    </div>
                  )}

                  {busy && (
                    <div className="busy-line">
                      <LoaderCircle size={16} className="spin" />
                      <span>{busyMessage}</span>
                    </div>
                  )}

                  <div className="import-footer">
                    <span>
                      <ShieldCheck size={14} />
                      Your source recording is preserved.
                    </span>

                    <span>Recommended: mono or stereo audio</span>
                  </div>
                </section>
              ) : (
                <>
                  <section className="asset-strip">
                    <div className="asset-file-icon">
                      <FileAudio size={21} />
                    </div>

                    <div className="asset-main">
                      <span className="asset-kicker">ACTIVE RECORDING</span>

                      <strong title={audio.filename}>
                        {audio.filename}
                      </strong>

                      <span className="asset-subtitle">
                        Ready for annotation
                        <span className="asset-dot" />
                        Mono · 16 kHz waveform copy
                      </span>
                    </div>

                    <div className="asset-stat">
                      <span>Duration</span>
                      <strong>{formatDuration(audio.duration)}</strong>
                    </div>

                    <div className="asset-stat">
                      <span>Sections</span>
                      <strong>{audio.chunk_count}</strong>
                    </div>

                    <div className="asset-actions">
                      <button
                        className="button button-outline button-small"
                        onClick={downloadAudio}
                        title="Download the original audio file"
                      >
                        <CloudDownload size={14} />
                        Download audio
                      </button>

                      <button
                        className="button button-outline button-small"
                        onClick={() => {
                          setAudio(null);
                          setAnnotations([]);
                          setSelection(null);
                          setChunkIndex(0);
                          setNotice('');
                        }}
                      >
                        <RefreshCw size={14} />
                        Change audio
                      </button>
                    </div>
                  </section>

                  <section className="workspace-grid">
                    <div className="panel waveform-panel">
                      <div className="panel-heading">
                        <div className="panel-title-group">
                          <div className="panel-icon blue-icon">
                            <Waves size={17} />
                          </div>

                          <div>
                            <h2>Waveform editor</h2>
                            <p>
                              Select a region to create an annotation segment.
                            </p>
                          </div>
                        </div>

                        <span className="live-tag">
                          <span />
                          LIVE SESSION
                        </span>
                      </div>

                      <div className="task-toolbar">
                        <div className="task-toolbar-copy">
                          <span>ANNOTATION TASK</span>
                          <small>{activeTask.hint}</small>
                        </div>

                        <label
                          className="task-select-wrap"
                          htmlFor="annotation-task-select"
                        >
                          <span>Task type</span>

                          <select
                            id="annotation-task-select"
                            value={annotationTask}
                            onChange={(event) => {
                              setAnnotationTask(event.target.value);
                              setSelection(null);
                              setTranscriptText('');
                            }}
                          >
                            {ANNOTATION_TASKS.map((task) => (
                              <option
                                key={task.value}
                                value={task.value}
                              >
                                {task.label}
                              </option>
                            ))}
                          </select>

                          <ChevronDown size={14} />
                        </label>
                      </div>

                      <div className="chunk-toolbar">
                        <div className="chunk-select-label">
                          <span>RECORDING SECTION</span>

                          <strong>
                            {String(chunkIndex + 1).padStart(2, '0')}
                            {' '}
                            <i>
                              / {String(audio.chunk_count).padStart(2, '0')}
                            </i>
                          </strong>
                        </div>

                        <div className="chunk-control">
                          <button
                            className="icon-button"
                            onClick={() => setChunkByDelta(-1)}
                            disabled={chunkIndex === 0}
                            aria-label="Previous section"
                          >
                            <ChevronLeft size={17} />
                          </button>

                          <div className="chunk-range">
                            <Clock3 size={14} />
                            {formatTime(chunkStart)}
                            <span>–</span>
                            {formatTime(chunkEnd)}
                          </div>

                          <button
                            className="icon-button"
                            onClick={() => setChunkByDelta(1)}
                            disabled={chunkIndex >= audio.chunk_count - 1}
                            aria-label="Next section"
                          >
                            <ChevronRight size={17} />
                          </button>
                        </div>

                        <div className="chunk-dropdown-wrap">
                          <select
                            aria-label="Choose audio section"
                            value={chunkIndex}
                            onChange={(event) =>
                              onChunkChange(Number(event.target.value))
                            }
                          >
                            {Array.from(
                              { length: audio.chunk_count },
                              (_, index) => (
                                <option value={index} key={index}>
                                  Section {index + 1} ·{' '}
                                  {formatTime(index * audio.chunk_seconds)}
                                  {' – '}
                                  {formatTime(
                                    Math.min(
                                      (index + 1) * audio.chunk_seconds,
                                      audio.duration
                                    )
                                  )}
                                </option>
                              )
                            )}
                          </select>

                          <ChevronDown size={14} />
                        </div>
                      </div>

                      <WaveformEditor
                        key={`${audio.id}-${chunkIndex}`}
                        audio={audio}
                        chunkIndex={chunkIndex}
                        chunkStart={chunkStart}
                        chunkEnd={chunkEnd}
                        annotations={annotations}
                        onSelection={handleSelection}
                      />

                      <div className="chunk-progress">
                        <div className="chunk-progress-track">
                          <div
                            style={{
                              width: `${
                                ((chunkIndex + 1) / audio.chunk_count) * 100
                              }%`,
                            }}
                          />
                        </div>

                        <div className="chunk-progress-label">
                          <span>Recording coverage</span>
                          <strong>
                            {Math.round(
                              ((chunkIndex + 1) / audio.chunk_count) * 100
                            )}
                            %
                          </strong>
                        </div>
                      </div>
                    </div>

                    <aside className="panel speaker-panel" id="speakers">
                      <div className="panel-heading speaker-heading">
                        <div className="panel-title-group">
                          <div className="panel-icon violet-icon">
                            <Users size={17} />
                          </div>

                          <div>
                            <h2>
                              {annotationTask === 'speaker_diarization' ||
                              annotationTask === 'overlap_speech'
                                ? 'Speaker labels'
                                : 'Task labels'}
                            </h2>

                            <p>
                              {annotationTask === 'speaker_diarization' ||
                              annotationTask === 'overlap_speech'
                                ? 'Choose who is speaking.'
                                : 'Configure the selected annotation task.'}
                            </p>
                          </div>
                        </div>

                        <button
                          className="icon-button"
                          title="Annotation settings"
                        >
                          <Settings2 size={16} />
                        </button>
                      </div>

                      {annotationTask === 'speaker_diarization' && (
                        <div className="speaker-list">
                          {SPEAKERS.map((speaker) => (
                            <button
                              key={speaker.id}
                              className={`speaker-option ${
                                selectedSpeaker === speaker.id
                                  ? 'speaker-active'
                                  : ''
                              }`}
                              onClick={() =>
                                setSelectedSpeaker(speaker.id)
                              }
                              style={{
                                '--speaker-color': speaker.color,
                                '--speaker-tint': speaker.tint,
                              }}
                            >
                              <span className="speaker-avatar">
                                {speaker.short}
                              </span>

                              <span className="speaker-name">
                                {speaker.id}
                              </span>

                              <span className="speaker-count">
                                {
                                  annotations.filter(
                                    (item) => item.speaker === speaker.id
                                  ).length
                                }
                              </span>

                              {selectedSpeaker === speaker.id && (
                                <span className="speaker-check">
                                  <Check size={13} />
                                </span>
                              )}
                            </button>
                          ))}
                        </div>
                      )}

                      {annotationTask === 'speaker_change_detection' && (
                        <div className="task-fields">
                          <label>
                            Speaker before
                            <select
                              value={fromSpeaker}
                              onChange={(event) =>
                                setFromSpeaker(event.target.value)
                              }
                            >
                              {SPEAKERS.map((speaker) => (
                                <option key={speaker.id}>
                                  {speaker.id}
                                </option>
                              ))}
                            </select>
                          </label>

                          <div className="task-transition-arrow">
                            ↓ speaker transition ↓
                          </div>

                          <label>
                            Speaker after
                            <select
                              value={toSpeaker}
                              onChange={(event) =>
                                setToSpeaker(event.target.value)
                              }
                            >
                              {SPEAKERS.map((speaker) => (
                                <option key={speaker.id}>
                                  {speaker.id}
                                </option>
                              ))}
                            </select>
                          </label>

                          <p className="task-help">
                            Select a short region around the point where the
                            active speaker changes.
                          </p>
                        </div>
                      )}

                      {annotationTask === 'voice_activity_detection' && (
                        <div className="task-fields">
                          <label>
                            Activity label
                            <select
                              value={vadLabel}
                              onChange={(event) =>
                                setVadLabel(event.target.value)
                              }
                            >
                              <option>Speech</option>
                              <option>Non-speech</option>
                            </select>
                          </label>

                          <p className="task-help">
                            Mark speech and non-speech intervals. This is
                            manual VAD annotation, not automatic detection.
                          </p>
                        </div>
                      )}

                      {annotationTask === 'transcription' && (
                        <div className="task-fields">
                          <label htmlFor="transcript-text">
                            Transcribed words
                          </label>

                          <textarea
                            id="transcript-text"
                            rows={4}
                            value={transcriptText}
                            onChange={(event) =>
                              setTranscriptText(event.target.value)
                            }
                            placeholder="Type the words spoken in this selected region…"
                          />

                          <p className="task-help">
                            The text will be saved with the selected start and
                            end timestamps.
                          </p>
                        </div>
                      )}

                      {annotationTask === 'emotion' && (
                        <div className="task-fields">
                          <label>
                            Emotion label
                            <select
                              value={emotionLabel}
                              onChange={(event) =>
                                setEmotionLabel(event.target.value)
                              }
                            >
                              {EMOTION_OPTIONS.map((emotion) => (
                                <option key={emotion}>
                                  {emotion}
                                </option>
                              ))}
                            </select>
                          </label>

                          <p className="task-help">
                            Choose the dominant perceived emotion for the
                            selected segment.
                          </p>
                        </div>
                      )}

                      {annotationTask === 'overlap_speech' && (
                        <div className="task-fields">
                          <label>
                            First speaker
                            <select
                              value={selectedSpeaker}
                              onChange={(event) =>
                                setSelectedSpeaker(event.target.value)
                              }
                            >
                              {SPEAKERS.map((speaker) => (
                                <option key={speaker.id}>
                                  {speaker.id}
                                </option>
                              ))}
                            </select>
                          </label>

                          <label>
                            Second speaker
                            <select
                              value={overlapSpeaker}
                              onChange={(event) =>
                                setOverlapSpeaker(event.target.value)
                              }
                            >
                              {SPEAKERS.map((speaker) => (
                                <option key={speaker.id}>
                                  {speaker.id}
                                </option>
                              ))}
                            </select>
                          </label>

                          <p className="task-help">
                            Mark the interval where both selected speakers
                            are audible.
                          </p>
                        </div>
                      )}

                      {annotationTask === 'sound_events' && (
                        <div className="task-fields">
                          <label>
                            Sound event
                            <select
                              value={soundEventLabel}
                              onChange={(event) =>
                                setSoundEventLabel(event.target.value)
                              }
                            >
                              {SOUND_EVENT_OPTIONS.map((eventName) => (
                                <option key={eventName}>
                                  {eventName}
                                </option>
                              ))}
                            </select>
                          </label>

                          <p className="task-help">
                            Use this for vocalizations and relevant
                            non-speech acoustic events.
                          </p>
                        </div>
                      )}

                      <div className="speaker-divider" />

                      <div className="selection-summary">
                        <div className="summary-head">
                          <span>NEW ANNOTATION</span>

                          <span
                            className={
                              selection
                                ? 'selection-status ready'
                                : 'selection-status'
                            }
                          >
                            {selection ? 'READY' : 'AWAITING REGION'}
                          </span>
                        </div>

                        {selection ? (
                          <>
                            <div className="selection-times">
                              <div>
                                <span>START TIME</span>
                                <strong>
                                  {formatTime(selection.start)}
                                </strong>
                                <small>
                                  {selection.start.toFixed(2)} sec
                                </small>
                              </div>

                              <div className="selection-arrow">→</div>

                              <div>
                                <span>END TIME</span>
                                <strong>
                                  {formatTime(selection.end)}
                                </strong>
                                <small>
                                  {selection.end.toFixed(2)} sec
                                </small>
                              </div>
                            </div>

                            <div className="selection-duration">
                              <Clock3 size={14} />
                              Segment length
                              <strong>
                                {selectedDuration.toFixed(2)}s
                              </strong>
                            </div>

                            {annotationTask === 'speaker_diarization' && (
                              <div className="assign-preview">
                                <span
                                  className="speaker-avatar small"
                                  style={{
                                    '--speaker-color': activeSpeaker.color,
                                    '--speaker-tint': activeSpeaker.tint,
                                  }}
                                >
                                  {activeSpeaker.short}
                                </span>

                                <span>
                                  Assigning to <strong>{selectedSpeaker}</strong>
                                </span>
                              </div>
                            )}
                          </>
                        ) : (
                          <div className="empty-selection">
                            <Scissors size={19} />
                            <p>
                              Drag across the waveform to mark a region. Your
                              selected timestamps will appear here.
                            </p>
                          </div>
                        )}

                        <button
                          className="button button-primary add-button"
                          onClick={addAnnotation}
                          disabled={!canAddAnnotation}
                        >
                          <Plus size={16} />
                          Add annotation
                        </button>
                      </div>
                    </aside>
                  </section>

                  <section className="panel annotations-panel" id="segments">
                    <div className="panel-heading annotation-header">
                      <div className="panel-title-group">
                        <div className="panel-icon green-icon">
                          <ListMusic size={17} />
                        </div>

                        <div>
                          <h2>
                            Annotation segments{' '}
                            <span className="count-badge">
                              {annotations.length}
                            </span>
                          </h2>

                          <p>
                            All labelled segments across the full recording.
                          </p>
                        </div>
                      </div>

                      <div className="annotation-tools">
                        <div className="search-wrap">
                          <Search size={15} />

                          <input
                            value={search}
                            onChange={(event) =>
                              setSearch(event.target.value)
                            }
                            placeholder="Search speaker or time"
                          />
                        </div>

                        <button
                          className="button button-outline button-small"
                          onClick={downloadJson}
                          disabled={!annotations.length}
                        >
                          <FileJson size={14} />
                          Export JSON
                        </button>
                      </div>
                    </div>

                    {visibleAnnotations.length ? (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>SEGMENT</th>
                              <th>TASK</th>
                              <th>START TIME</th>
                              <th>END TIME</th>
                              <th>DURATION</th>
                              <th>ANNOTATION</th>
                              <th aria-label="Actions" />
                            </tr>
                          </thead>

                          <tbody>
                            {visibleAnnotations.map((item, index) => {
                              const speaker =
                                SPEAKERS.find(
                                  (entry) => entry.id === item.speaker
                                ) || SPEAKERS[0];

                              return (
                                <tr key={item.id}>
                                  <td>
                                    <span className="segment-number">
                                      {String(index + 1).padStart(2, '0')}
                                    </span>

                                    <span className="segment-wave">
                                      <AudioLines size={14} />
                                    </span>
                                  </td>

                                  <td>{getTaskLabel(item.task)}</td>

                                  <td className="time-cell">
                                    {formatTime(item.start)}
                                    <small>{item.start.toFixed(2)}s</small>
                                  </td>

                                  <td className="time-cell">
                                    {formatTime(item.end)}
                                    <small>{item.end.toFixed(2)}s</small>
                                  </td>

                                  <td>
                                    {(item.end - item.start).toFixed(2)}s
                                  </td>

                                  <td>
                                    <span
                                      className="speaker-chip"
                                      style={{
                                        '--speaker-color': speaker.color,
                                        '--speaker-tint': speaker.tint,
                                      }}
                                    >
                                      <span />
                                      {getAnnotationLabel(item)}
                                    </span>
                                  </td>

                                  <td>
                                    <button
                                      className="icon-button delete-button"
                                      onClick={() =>
                                        deleteAnnotation(item.id)
                                      }
                                      title="Delete annotation"
                                    >
                                      <Trash2 size={15} />
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="empty-table">
                        <div className="empty-table-icon">
                          <Mic2 size={22} />
                        </div>

                        <strong>
                          {annotations.length
                            ? 'No matching segments'
                            : 'No annotations yet'}
                        </strong>

                        <p>
                          {annotations.length
                            ? 'Try another search term.'
                            : 'Select a speech region above, assign a speaker, and add your first annotation.'}
                        </p>
                      </div>
                    )}

                    <div className="table-footer">
                      <span>
                        <ShieldCheck size={14} />
                        Timestamps are relative to the full recording.
                      </span>

                      <span>
                        {annotations.length} segment
                        {annotations.length === 1 ? '' : 's'} ·{' '}
                        {new Set(
                          annotations
                            .flatMap((item) => [
                              item.speaker,
                              item.from_speaker,
                              item.to_speaker,
                              ...(item.speakers || []),
                            ])
                            .filter(Boolean)
                        ).size}{' '}
                        speaker labels referenced
                      </span>
                    </div>
                  </section>

                  <section className="export-strip">
                    <div className="export-icon">
                      <FileJson size={20} />
                    </div>

                    <div>
                      <strong>
                        Your annotation data is ready to export
                      </strong>

                      <p>
                        Download a structured JSON file with full-recording
                        timestamps and speaker labels.
                      </p>
                    </div>

                    <button
                      className="button button-primary"
                      onClick={downloadJson}
                    >
                      <CloudDownload size={16} />
                      Download annotations.json
                    </button>
                  </section>
                                </>
              )}
            </>
          )}

          <footer className="page-footer">
<span>© 2026 Audio Annotation Studio</span>)
            <span>
              <Headphones size={14} />
              Built for speech data collection
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
