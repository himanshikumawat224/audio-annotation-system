/**
 * Data Collection Component
 *
 * Manages the speech data collection workflow.
 * Allows users to:
 * - Select a domain and language.
 * - Generate sentences using the backend Gemini API.
 * - Record sentences using the microphone.
 * - Preview and upload audio recordings.
 * - Track recording progress.
 * - Restore previously saved session data.
 */
import React, { useState, useEffect, useRef } from "react";
// Base URL used to communicate with the FastAPI backend.
const API_BASE =
  import.meta.env.VITE_API_URL || "http://localhost:8000";
// Languages available for speech sentence generation and recording.
const INDIAN_LANGUAGES = [
  "Assamese", "Bengali", "Bodo", "Dogri", "English",
  "Gujarati", "Hindi", "Kannada", "Kashmiri", "Konkani",
  "Maithili", "Malayalam", "Manipuri (Meitei)", "Marathi",
  "Nepali", "Odia", "Punjabi", "Sanskrit", "Santali",
  "Sindhi", "Tamil", "Telugu", "Urdu",
];
// Predefined subject domains used to generate context-specific sentences.
const DOMAINS = [
  "Legal",
  "Agriculture",
  "Education",
  "Healthcare",
  "Finance & Banking",
  "Government & Public Services",
  "Science & Technology",
  "Environment & Climate",
  "Business & Commerce",
  "Culture & History",
  "Travel & Tourism",
  "Sports",
  "Daily Life",
];
// Creates a delay between consecutive sentence-generation status checks.
const sleep = (ms) =>
  new Promise((resolve) => setTimeout(resolve, ms));
// Current and previous local storage keys.
const STORAGE_KEY = "audio_annotation_studio_data_collection";
const OLD_STORAGE_KEY = "aurallab_data_collection";

/**
 * Restores saved session data from localStorage.
 * Migrates data from the previous storage key when necessary.
 */
const loadSavedData = () => {
  try {
    const currentData = localStorage.getItem(STORAGE_KEY);

    if (currentData) {
      return JSON.parse(currentData);
    }

    const oldData = localStorage.getItem(OLD_STORAGE_KEY);

    if (oldData) {
      const parsedData = JSON.parse(oldData);
      localStorage.setItem(STORAGE_KEY, oldData);
      localStorage.removeItem(OLD_STORAGE_KEY);
      return parsedData;
    }

    return null;
  } catch (error) {
    console.error("Could not restore saved session:", error);
    return null;
  }
};
/**
 * DataCollection Component
 *
 * Manages sentence generation and audio recording.
 * Maintains session information, recording progress,
 * microphone state, and uploaded audio previews.
 */
export default function DataCollection() {
  // Restore previously saved session data and initialize form values.
  const [savedData] = useState(loadSavedData);

  const [domain, setDomain] = useState(
    savedData?.domain || savedData?.session?.domain || ""
  );

  const [description, setDescription] = useState(
    savedData?.description || savedData?.session?.description || ""
  );

  const [language, setLanguage] = useState(
    savedData?.language || savedData?.session?.language || ""
  );

  const [sentenceCount, setSentenceCount] = useState(
  savedData?.sentenceCount || savedData?.session?.sentence_count || "20"
);
// Track API requests, sentence generation, and user feedback.
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);

  const [message, setMessage] = useState(
    savedData?.sentences?.length
      ? "Previous session restored successfully."
      : ""
  );

  const [error, setError] = useState("");
// Store the active data collection session and its generated sentences.
  const [session, setSession] = useState(savedData?.session || null);

  const [sentences, setSentences] = useState(
    savedData?.sentences || []
  );
  // Manage recording navigation, microphone status, and audio previews.
  const [activeScreen, setActiveScreen] = useState("generate");
const [currentSentenceIndex, setCurrentSentenceIndex] = useState(0);
const [recordingSentenceId, setRecordingSentenceId] = useState(null);
const [uploadingSentenceId, setUploadingSentenceId] = useState(null);
const [audioPreviews, setAudioPreviews] = useState({});
const [recordedBlob, setRecordedBlob] = useState(null);
const [recordedAudioUrl, setRecordedAudioUrl] = useState("");
const [isRecording, setIsRecording] = useState(false);
const [recordingTime, setRecordingTime] = useState(0);
// Converts recording duration from seconds into MM:SS format.
const formatRecordingTime = (seconds) => {
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;

  return `${String(minutes).padStart(2, "0")}:${String(remainingSeconds).padStart(2, "0")}`;
};
// Maintain references to recording resources without triggering re-renders.
const mediaRecorderRef = useRef(null);
const audioChunksRef = useRef([]);
const audioStreamRef = useRef(null);
// Live waveform visualizer
const canvasRef = useRef(null);
const audioContextRef = useRef(null);
const animationFrameRef = useRef(null);
const fileInputRefs = useRef({});
// Persist session details and generated sentences in browser local storage.
  useEffect(() => {
  if (!session) {
    localStorage.removeItem(STORAGE_KEY);
    return;
  }

  const dataToSave = {
    session,
    sentences,
    domain,
    description,
    language,
    sentenceCount,
  };

  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(dataToSave)
  );
}, [
  session,
  sentences,
  domain,
  description,
  language,
  sentenceCount,
]);
// Update the recording duration every second while recording is active.
useEffect(() => {
  let timer;

  if (isRecording) {
    timer = setInterval(() => {
      setRecordingTime((previous) => previous + 1);
    }, 1000);
  }

  return () => clearInterval(timer);
}, [isRecording]);
/**
 * Uploads a recorded or selected audio file to the backend.
 *
 * @param {number|string} sentenceId - ID of the sentence being recorded.
 * @param {File} file - Audio file to upload.
 * @returns {Promise<boolean|undefined>} Whether the upload succeeded, or undefined if no session exists.
 */
const uploadRecording = async (sentenceId, file) => {
  if (!session?.session_id) {
    setError("Please generate a session before uploading audio.");
    return;
  }

  setUploadingSentenceId(sentenceId);
  setError("");
  setMessage("");

  try {
    const formData = new FormData();
    formData.append("session_id", session.session_id);
    formData.append("sentence_id", String(sentenceId));
    formData.append("file", file);

    const response = await fetch(
      `${API_BASE}/api/data-collection/recording/upload`,
      {
        method: "POST",
        body: formData,
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Audio upload failed.");
    }

    const updatedRecording = {
      audio_id: data.audio_id,
      filename: file.name,
    };

    setSentences((previous) =>
      previous.map((sentence) =>
        sentence.id === sentenceId
          ? {
              ...sentence,
              recording_status: "recorded",
              recording: updatedRecording,
            }
          : sentence
      )
    );

    setSession((previous) => {
      if (!previous) return previous;

      return {
        ...previous,
        sentences: (previous.sentences || []).map((sentence) =>
          sentence.id === sentenceId
            ? {
                ...sentence,
                recording_status: "recorded",
                recording: updatedRecording,
              }
            : sentence
        ),
      };
    });

    setAudioPreviews((previous) => {
      const oldUrl = previous[sentenceId]?.url;

      if (oldUrl?.startsWith("blob:")) {
        URL.revokeObjectURL(oldUrl);
      }

      return {
        ...previous,
        [sentenceId]: {
          url: URL.createObjectURL(file),
          name: file.name,
        },
      };
    });

    setMessage(`Audio saved for sentence ${sentenceId}.`);
    return true ; 
  } catch (err) {
    setError(err.message || "Could not upload audio.");
    return false;
  } finally {
    setUploadingSentenceId(null);
  }
};
/**
 * Submits the reviewed recording for the current sentence.
 * Moves to the next sentence after a successful upload.
 */
const submitCurrentRecording = async () => {
  if (!recordedBlob) {
    setError("Please record and review the sentence first.");
    return;
  }

  const currentSentence = sentences[currentSentenceIndex];

  if (!currentSentence) return;

  const extension = recordedBlob.type.includes("ogg")
    ? "ogg"
    : "webm";

  const file = new File(
    [recordedBlob],
    `sentence_${currentSentence.id}_recording.${extension}`,
    { type: recordedBlob.type || "audio/webm" }
  );

  const success = await uploadRecording(
    currentSentence.id,
    file
  );

  if (success) {
    if (recordedAudioUrl) {
      URL.revokeObjectURL(recordedAudioUrl);
    }

    setRecordedBlob(null);
    setRecordedAudioUrl("");

    setCurrentSentenceIndex((previous) => previous + 1);
  }
};


/**
 * Handles audio file selection and uploads the selected recording.
 *
 * @param {number|string} sentenceId - ID of the sentence.
 * @param {Event} event - File input change event.
 */
const handleFileChange = async (sentenceId, event) => {
  const file = event.target.files?.[0];

  if (file) {
    await uploadRecording(sentenceId, file);
  }

  event.target.value = "";
};


/**
 * Starts microphone recording for the selected sentence.
 *
 * Requests microphone access, initializes MediaRecorder,
 * and displays a live waveform using the Web Audio API.
 *
 * @param {number|string} sentenceId - ID of the sentence being recorded.
 */
const startRecording = async (sentenceId) => {
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      throw new Error("Your browser does not support microphone recording.");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: true,
    });

    audioStreamRef.current = stream;
    audioChunksRef.current = [];

// Connect microphone to live waveform visualizer
const audioContext = new (
  window.AudioContext || window.webkitAudioContext
)();

audioContextRef.current = audioContext;
await audioContext.resume();

const analyser = audioContext.createAnalyser();
analyser.fftSize = 2048;

const microphoneSource = audioContext.createMediaStreamSource(stream);
microphoneSource.connect(analyser);

const canvas = canvasRef.current;
const canvasContext = canvas?.getContext("2d");

const drawWaveform = () => {
  if (!canvas || !canvasContext) return;

  const bufferLength = analyser.fftSize;
  const dataArray = new Uint8Array(bufferLength);

  analyser.getByteTimeDomainData(dataArray);

  canvasContext.clearRect(0, 0, canvas.width, canvas.height);

  canvasContext.beginPath();
  canvasContext.lineWidth = 3;
  canvasContext.strokeStyle = "#4169a8";

  const sliceWidth = canvas.width / bufferLength;
  let x = 0;

  for (let i = 0; i < bufferLength; i++) {
    const value = dataArray[i] / 128;
    const y = (value * canvas.height) / 2;

    if (i === 0) {
      canvasContext.moveTo(x, y);
    } else {
      canvasContext.lineTo(x, y);
    }

    x += sliceWidth;
  }

  canvasContext.stroke();
animationFrameRef.current = requestAnimationFrame(drawWaveform);
};

drawWaveform();


    const recorder = new MediaRecorder(stream);
    mediaRecorderRef.current = recorder;

    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        audioChunksRef.current.push(event.data);
      }
    };

    recorder.onstop = () => {
  stream.getTracks().forEach((track) => track.stop());
  audioStreamRef.current = null;
  // Stop waveform animation
if (animationFrameRef.current) {
  cancelAnimationFrame(animationFrameRef.current);
  animationFrameRef.current = null;
}

// Close microphone audio processing
if (audioContextRef.current) {
  audioContextRef.current.close();
  audioContextRef.current = null;
}

// Clear waveform canvas
const canvas = canvasRef.current;
const context = canvas?.getContext("2d");

if (canvas && context) {
  context.clearRect(0, 0, canvas.width, canvas.height);
}

  const blob = new Blob(audioChunksRef.current, {
    type: recorder.mimeType || "audio/webm",
  });

  if (recordedAudioUrl) {
    URL.revokeObjectURL(recordedAudioUrl);
  }

  setRecordedBlob(blob);
  setRecordedAudioUrl(URL.createObjectURL(blob));
  setIsRecording(false);
  setRecordingSentenceId(null);
};
  
// Clear any previous temporary recording
if (recordedAudioUrl) {
  URL.revokeObjectURL(recordedAudioUrl);
}

setRecordedAudioUrl("");
setRecordedBlob(null);
setRecordingTime(0);
recorder.start();
setRecordingSentenceId(sentenceId);
setIsRecording(true);
  } catch (err) {
    setError(err.message || "Could not access your microphone.");
  }
};


/**
 * Stops the active microphone recording.
 * Finalizes the audio blob and prepares it for playback and submission.
 */
const stopRecording = () => {
  if (mediaRecorderRef.current?.state === "recording") {
    mediaRecorderRef.current.stop();
  }
};

/**
 * Creates a new data collection session.
 *
 * Validates the selected domain, language, and sentence count,
 * sends the session details to the backend, and starts generation.
 *
 * @param {Event} e - Form submission event.
 */
const handleSubmit = async (e) => {
  e.preventDefault();

  setMessage("");
  setError("");
  setSession(null);
  setSentences([]);

  if (!domain || !language) {
    setError("Please select a domain and language.");
    return;
  }

  if (
    sentenceCount &&
    (
      !Number.isInteger(Number(sentenceCount)) ||
      Number(sentenceCount) < 1 ||
      Number(sentenceCount) > 500
    )
  ) {
    setError("Enter a whole number between 1 and 500.");
    return;
  }

  const payload = {
    domain,
    description: description.trim() || null,
    language,
    sentence_count: sentenceCount
      ? Number(sentenceCount)
      : null,
  };

  setLoading(true);

  try {
    // First create the session
    const response = await fetch(
      `${API_BASE}/api/data-collection/session`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || "Unable to create data collection session."
      );
    }

    // Save session and immediately start generation
    setSession(data.session);
    await handleGenerate(data.session);

  } catch (err) {
    console.error("Session creation error:", err);
    setError(err.message || "Could not connect to the backend.");
  } finally {
    setLoading(false);
  }
};

/**
 * Starts Gemini-based sentence generation for the active session.
 *
 * Sends a generation request to the backend and periodically
 * checks the task status until generation succeeds or fails.
 *
 * @param {Object} [activeSession=session] - Session for which sentences are generated.
 */
 const handleGenerate = async (activeSession = session) => {
  if (!activeSession?.session_id) {
      setError("Please create a session first.");
      return;
    }

    setGenerating(true);
    setError("");
    setMessage("Starting sentence generation...");
    setSentences([]);

    try {
      const startResponse = await fetch(
        `${API_BASE}/api/data-collection/generate`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
          session_id: activeSession.session_id,
          }),
        }
      );

      const startData = await startResponse.json();

      if (!startResponse.ok) {
        throw new Error(
          startData.detail || "Could not start sentence generation."
        );
      }
// Store the task ID returned by the backend for status tracking.
      const taskId = startData.task_id;

      setMessage("Gemini is generating your sentences...");

      // Poll the backend every three seconds, for a maximum of 60 attempts.
      for (let attempt = 0; attempt < 60; attempt++) {
        await sleep(3000);

        const statusResponse = await fetch(
          `${API_BASE}/api/data-collection/generation/${taskId}`
        );

        const statusData = await statusResponse.json();

        if (!statusResponse.ok) {
          throw new Error(
            statusData.detail || "Unable to check generation status."
          );
        }
// Save generated sentences when the backend reports completion.
        if (statusData.status === "completed") {
          const generatedSentences = statusData.result;

          if (!Array.isArray(generatedSentences)) {
            throw new Error(
              "Generation completed, but the sentence data format is invalid."
            );
          }

          setSentences(generatedSentences);

          setSession((previous) => ({
            ...previous,
            status: "generated",
            sentences: generatedSentences,
          }));

          setMessage(
            `${generatedSentences.length} sentences generated successfully!`
          );

          return;
        }
// Stop the generation workflow if the backend reports a failure.
        if (statusData.status === "failed") {
          throw new Error(
            statusData.error || "Gemini sentence generation failed."
          );
        }

        setMessage(
          statusData.status === "queued"
            ? "Your generation request is queued..."
            : "Gemini is generating your sentences..."
        );
      }

      throw new Error(
        "Generation is taking longer than expected. Please check again."
      );

    } catch (err) {
      console.error("Sentence generation error:", err);
      setError(err.message || "Sentence generation failed.");

    } finally {
      setGenerating(false);
    }
  };
// Render the sentence generation and audio recording interfaces.
  return (
    <div className="collection-page">
     
     {activeScreen === "generate" ? (
  <>
    <div className="collection-header">
  <div>
    <span className="section-eyebrow">
      <span>〰</span> SPEECH DATA WORKSPACE
    </span>
    <h1>Sentence generation</h1>
    <p>
      Shape a focused set of spoken prompts, then move straight into your
      recording session.
    </p>
  </div>
</div>

      <form className="collection-form" onSubmit={handleSubmit}>

        <div className="collection-field">
          <label htmlFor="domain">Select Domain *</label>

          <select
            id="domain"
            value={domain}
            onChange={(e) => {
              setDomain(e.target.value);
              setError("");
              setSession(null);
              setSentences([]);
              setMessage("");
            }}
            required
          >
            <option value="">Choose a domain</option>

            {DOMAINS.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </div>

        <div className="collection-field">
          <label htmlFor="description">
            Topic Description
            <span className="optional-label"> (Optional)</span>
          </label>

          <textarea
            id="description"
            rows="4"
            placeholder="Example: Newton's laws of motion, crop diseases, Indian history..."
            value={description}
            onChange={(e) => setDescription(e.target.value)}
          />

          <small>
            Leave blank to explore general content within your selected domain.
          </small>
        </div>

        <div className="collection-field">
          <label htmlFor="language">Select Language *</label>

          <select
            id="language"
            value={language}
            onChange={(e) => {
              setLanguage(e.target.value);
              setError("");
              setSession(null);
              setSentences([]);
              setMessage("");
            }}
            required
          >
            <option value="">Choose a language</option>

            {INDIAN_LANGUAGES.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </div>

        <div className="collection-field">
          <label htmlFor="sentenceCount">
            Number of Sentences
            <span className="optional-label"> (Optional)</span>
          </label>

          <input
            id="sentenceCount"
            type="number"
            min="1"
            max="500"
            step="1"
            placeholder="Leave blank for default batch"
            value={sentenceCount}
            onChange={(e) => {
              setSentenceCount(e.target.value);
              setError("");
              setSession(null);
              setSentences([]);
              setMessage("");
            }}
          />

          <small>
            Leave blank to use the default batch of 20 sentences.
          </small>
        </div>

 <button
  className="collection-submit"
  type="submit"
  disabled={loading || generating}
>
  {loading || generating ? (
    "Generating Sentences..."
  ) : (
    <>
      <span className="generate-icon">✦</span>
      Generate Sentences
    </>
  )}
</button>

      </form>

      {error && (
        <p className="collection-message" role="alert">
          {error}
        </p>
      )}

    {message && !generating && !message.includes("generating") && (
  <p className="collection-message" role="status">
    {message}
  </p>
)}

      
      {sentences.length > 0 && (
        <section className="generated-sentences">

       <h2>Generated Sentences</h2>

<p>
  {sentences.length} sentences generated in {session?.language || language}.
</p>

<div className="sentence-progress">
  <div className="progress-info">
    <span>Recording progress</span>
    <strong>
      {sentences.filter(
        (sentence) => sentence.recording_status === "recorded"
      ).length} / {sentences.length} completed
    </strong>
  </div>

  <div className="progress-track">
    <div
      className="progress-fill"
      style={{
        width: `${
          sentences.length
            ? (sentences.filter(
                (sentence) => sentence.recording_status === "recorded"
              ).length / sentences.length) * 100
            : 0
        }%`,
      }}
    />
  </div>
</div>
          <div className="sentence-list">
  {sentences.map((sentence) => (
    <article
      className="sentence-card"
      key={sentence.id}
    >
      <div className="sentence-card-header">
        <strong>Sentence {sentence.id}</strong>

        <span className="recording-status">
          {sentence.recording_status}
        </span>
      </div>

      <p className="sentence-text">
        {sentence.text}
      </p>
      


    </article>
  ))}
</div>
<div className="ready-to-record">
  <div className="ready-to-record-content">
    <div className="ready-record-icon">🎙</div>

    <div>
      <h3>Ready to record your voice?</h3>
      <p>
        {sentences.length} sentences · {session?.language || language}
      </p>
    </div>
  </div>

  <button
    type="button"
    className="ready-record-button"
    onClick={() => {
      const firstPending = sentences.findIndex(
        (sentence) => sentence.recording_status !== "recorded"
      );

      setCurrentSentenceIndex(firstPending === -1 ? 0 : firstPending);
      setActiveScreen("record");
    }}
  >
    Start Recording <span>→</span>
  </button>
</div>
        </section>
        )}
  </>
) : (
 <section className="generated-sentences recording-page">
  <span className="recording-eyebrow">
    <span>〰</span> SPEECH DATA WORKSPACE
  </span>

  <h2>Record your voice</h2>

  <p className="recording-subtitle">
    Read each sentence aloud and review your recording before submitting.
  </p>

  {currentSentenceIndex >= sentences.length ? (
  <div className="recording-completion">
    <div className="completion-icon">✓</div>

    <span className="completion-eyebrow">
      RECORDING SESSION COMPLETE
    </span>

    <h3>All sentences recorded!</h3>

    <p>
      Great work! You have successfully completed your
      recording session.
    </p>

    <button
      type="button"
      className="completion-back-button"
      onClick={() => setActiveScreen("generate")}
    >
      <span>←</span> Back to Sentence Generation
    </button>
  </div>
  ) : (
    <>
      <div className="recording-step-header">
  <div>
    <span className="step-label">CURRENT SENTENCE</span>
    <h3>
      Sentence {currentSentenceIndex + 1}
      <span> of {sentences.length}</span>
    </h3>
  </div>

  <span className="step-counter">
    {currentSentenceIndex + 1} / {sentences.length}
  </span>
</div>

      <div className="recording-sentence-card">
  <div className="sentence-card-label">
    <span>READ ALOUD</span>
    <span>Sentence {currentSentenceIndex + 1}</span>
  </div>

  <p className="sentence-text">
    {sentences[currentSentenceIndex]?.text}
  </p>
</div>
      <div className="live-waveform">
  <div className="waveform-label">
    <span className="waveform-dot"></span>
    <span className={`waveform-status-dot ${isRecording ? "is-recording" : ""}`} />
<span>
  {isRecording ? "Recording in progress..." : "Microphone waveform"}
</span>
    <span className="recording-timer">
  {formatRecordingTime(recordingTime)}
</span>
  </div>

  <canvas
    ref={canvasRef}
    width={900}
    height={120}
  />
</div>

      <button
  type="button"
  className={`recording-control-button ${
    recordingSentenceId === sentences[currentSentenceIndex]?.id
      ? "stop-recording-button"
      : "start-recording-button"
  }`}
  onClick={() =>
    recordingSentenceId === sentences[currentSentenceIndex]?.id
      ? stopRecording()
      : startRecording(sentences[currentSentenceIndex]?.id)
  }
  disabled={uploadingSentenceId !== null}
>
  {recordingSentenceId === sentences[currentSentenceIndex]?.id ? (
    <>
      <span>■</span> Stop Recording
    </>
  ) : (
    <>
      <span>🎙</span> Record Audio
    </>
  )}
</button>

      {recordedAudioUrl && (
  <div className="audio-preview">
    <div className="preview-heading">
      <div>
        <span className="preview-label">REVIEW RECORDING</span>
        <h4>Listen to your sentence</h4>
      </div>
      <span className="preview-check">✓ Ready</span>
    </div>

    <audio controls src={recordedAudioUrl} />

    <button
      type="button"
      className="rerecord-button"
      onClick={() => {
        URL.revokeObjectURL(recordedAudioUrl);
        setRecordedAudioUrl("");
        setRecordedBlob(null);
        startRecording(sentences[currentSentenceIndex]?.id);
      }}
    >
      <span>↻</span> Re-record
    </button>
  </div>
)}

     <button
  type="button"
  className="submit-recording-button"
  onClick={submitCurrentRecording}
  disabled={!recordedBlob || uploadingSentenceId !== null}
>
  {uploadingSentenceId !== null ? (
    "Saving Recording..."
  ) : (
    <>
      <span>✓</span> Submit & Next Sentence <span>→</span>
    </>
  )}
</button>

      <button
  type="button"
  className="back-to-generation-button"
  onClick={() => setActiveScreen("generate")}
>
  <span>←</span> Back to Sentence Generation
</button>
    </>
  )}
</section>
)}
    </div>
  );
}