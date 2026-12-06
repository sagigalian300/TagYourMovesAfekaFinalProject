"use client";

import { useState, useRef, useEffect } from 'react';
import { io } from 'socket.io-client';
import Button from '@/components/ui/Button';

// Socket.IO Server Host Configuration
const SOCKET_SERVER_URL = 'http://localhost:3005';
const EXTRACTION_FPS = 25;
const TEAM_ASSIGNMENT_INTERVAL = 25;

/**
 * Collapses 512-dim signature arrays for readable JSON previews in console outputs.
 * 
 * @param frame Incoming tracked frame object.
 * @returns Serialized JSON string with collapsed signature vectors.
 */
const formatSampleJson = (frame) => {
  if (!frame) return "";
  return JSON.stringify(
    frame,
    (key, value) => {
      if (key === 'signature' && Array.isArray(value)) {
        return `[${value.length} floats]`;
      }
      return value;
    },
    2
  );
};

export default function BackendTrackerTest() {
  const [file, setFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  // Pipeline Execution States
  const [status, setStatus] = useState("idle"); // idle, processing, done, error
  const [progressMsg, setProgressMsg] = useState("");
  const [trackedFrames, setTrackedFrames] = useState([]);
  const [totalFrames, setTotalFrames] = useState(0);
  const [processingTime, setProcessingTime] = useState(null);
  const [error, setError] = useState(null);

  // Fullscreen UI State
  const [isFullscreen, setIsFullscreen] = useState(false);

  // DOM & Execution Refs
  const fileInputRef = useRef(null);
  const visualVideoRef = useRef(null);
  const canvasRef = useRef(null);
  const animationRef = useRef(null);
  const socketRef = useRef(null);
  const startTimeRef = useRef(null);

  // --- Socket.IO Lifecycle Management ---
  useEffect(() => {
    socketRef.current = io(SOCKET_SERVER_URL, {
      transports: ['websocket'],
      autoConnect: true,
    });

    socketRef.current.on('connect', () => {
      console.log('[Socket] Connected to orchestrator with ID:', socketRef.current.id);
    });

    socketRef.current.on('disconnect', () => {
      console.log('[Socket] Disconnected from orchestrator');
    });

    return () => {
      if (socketRef.current) {
        socketRef.current.disconnect();
      }
    };
  }, []);

  // --- Drag & Drop Handlers ---
  const handleDragOver = (e) => { e.preventDefault(); setIsDragging(true); };
  const handleDragLeave = (e) => { e.preventDefault(); setIsDragging(false); };
  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  };

  const handleFileSelection = (selectedFile) => {
    if (!selectedFile.type.startsWith('video/')) {
      setError("Please select a valid video file.");
      return;
    }
    setFile(selectedFile);
    setVideoUrl(URL.createObjectURL(selectedFile));
    setTrackedFrames([]);
    setTotalFrames(0);
    setProcessingTime(null);
    setStatus("idle");
    setError(null);
    setIsFullscreen(false);
  };

  // --- Core Socket Pipeline Execution ---
  const handleRunPipeline = async () => {
    if (!file || !socketRef.current) return;

    // Estimate total frames using video duration and sampling FPS
    const videoDuration = visualVideoRef.current?.duration || 0;
    const estimatedFrames = Math.floor(videoDuration * EXTRACTION_FPS);
    setTotalFrames(estimatedFrames);

    setStatus("processing");
    setProgressMsg("Uploading video file to server...");
    setError(null);
    setTrackedFrames([]);
    setProcessingTime(null);

    startTimeRef.current = performance.now();

    try {
      // Step 1: Upload video file via HTTP multipart request
      const formData = new FormData();
      formData.append('video', file);

      const uploadResponse = await fetch('http://localhost:3005/api/analyze/upload', {
        method: 'POST',
        body: formData,
      });

      const uploadData = await uploadResponse.json();

      if (!uploadResponse.ok) {
        throw new Error(uploadData?.error || 'Failed to upload video file to server.');
      }

      const serverVideoPath = uploadData.videoPath;
      setProgressMsg("Video uploaded. Streaming frame analysis over Socket.IO...");

      // Step 2: Register socket listeners for frame updates
      socketRef.current.off('frame_processed');
      socketRef.current.off('analysis_complete');
      socketRef.current.off('analysis_error');

      socketRef.current.on('frame_processed', (incomingFrame) => {
        setTrackedFrames((prevFrames) => {
          const updated = [...prevFrames, incomingFrame];
          const totalStr = estimatedFrames > 0 ? `/ ${estimatedFrames}` : '';
          setProgressMsg(`Processed ${updated.length} ${totalStr} frames live...`);
          return updated;
        });
      });

      socketRef.current.on('analysis_complete', (data) => {
        const elapsedSeconds = ((performance.now() - startTimeRef.current) / 1000).toFixed(2);
        setProcessingTime(elapsedSeconds);
        setStatus("done");
        setProgressMsg(`Pipeline completed successfully! Total frames: ${data.totalFrames}`);
      });

      socketRef.current.on('analysis_error', (data) => {
        setError(data.error || "Pipeline execution failed.");
        setStatus("error");
      });

      // Step 3: Trigger backend streaming pipeline
      socketRef.current.emit(
        'start_analysis',
        {
          videoPath: serverVideoPath,
          fps: EXTRACTION_FPS,
          teamAssignmentInterval: TEAM_ASSIGNMENT_INTERVAL,
        },
        (ack) => {
          if (ack?.status === 'error') {
            setError(ack.error);
            setStatus("error");
          }
        }
      );
    } catch (err) {
      setError(err.message || "Pipeline execution failed.");
      setStatus("error");
    }
  };

  const handleClear = () => {
    setFile(null);
    setVideoUrl(null);
    setTrackedFrames([]);
    setTotalFrames(0);
    setProcessingTime(null);
    setStatus("idle");
    setError(null);
    setIsFullscreen(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
    if (animationRef.current) cancelAnimationFrame(animationRef.current);
  };

  // --- Visualization Synchronization (Video + Canvas Overlay) ---
  const drawBoxesForCurrentTime = () => {
    if (!visualVideoRef.current || !canvasRef.current || trackedFrames.length === 0) return;

    const video = visualVideoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    if (canvas.width !== video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const currentMs = video.currentTime * 1000;

    let closestFrame = trackedFrames[0];
    let minDiff = Math.abs(closestFrame.timestamp_ms - currentMs);

    for (let i = 1; i < trackedFrames.length; i++) {
      const diff = Math.abs(trackedFrames[i].timestamp_ms - currentMs);
      if (diff < minDiff) {
        minDiff = diff;
        closestFrame = trackedFrames[i];
      }
    }

    if (minDiff > (1000 / EXTRACTION_FPS) * 1.5) {
      animationRef.current = requestAnimationFrame(drawBoxesForCurrentTime);
      return;
    }

    // Check if Team Assignment was executed on this frame (Modulo check)
    const isTeamAssignmentFrame =
      TEAM_ASSIGNMENT_INTERVAL > 0 &&
      closestFrame.frame_number !== undefined &&
      closestFrame.frame_number % TEAM_ASSIGNMENT_INTERVAL === 0;

    // Draw Team Assignment indicator badge at top-left of canvas
    if (isTeamAssignmentFrame) {
      ctx.save();
      ctx.fillStyle = 'rgba(234, 179, 8, 0.9)'; // Yellow
      ctx.fillRect(15, 15, 230, 26);
      ctx.fillStyle = '#000000';
      ctx.font = 'bold 12px monospace';
      ctx.fillText(`⚡ TEAM RE-CLUSTERED (#${closestFrame.frame_number})`, 22, 32);
      ctx.restore();
    }

    // 1. Draw Rims (Green Bounding Boxes)
    closestFrame.rims?.forEach(rim => {
      const { x1, y1, x2, y2 } = rim;
      if (x1 === undefined) return;

      ctx.save();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#10b981'; // Green
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 10px monospace';
      ctx.fillText('RIM', x1 + 2, y1 - 4);
      ctx.restore();
    });

    // 2. Draw Ball (Original Orange vs Repaired Pink)
    if (closestFrame.ball) {
      const { x1, y1, x2, y2, confidence } = closestFrame.ball;
      if (x1 !== undefined) {
        const width = x2 - x1;
        const height = y2 - y1;

        const isRepaired = confidence === 0.0;
        const ballColor = isRepaired ? '#ec4899' : '#f59e0b'; // Pink for Repaired, Orange for Original
        const confPercent = isRepaired ? 'Repaired' : `${(confidence * 100).toFixed(0)}%`;
        const label = `BALL (${confPercent})`;

        ctx.save();
        ctx.lineWidth = 3;
        ctx.strokeStyle = ballColor;
        ctx.strokeRect(x1, y1, width, height);

        ctx.font = 'bold 11px monospace';
        const textWidth = ctx.measureText(label).width;
        ctx.fillStyle = ballColor;
        ctx.fillRect(x1, y1 - 18, textWidth + 6, 18);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, x1 + 3, y1 - 4);
        ctx.restore();
      }
    }

    // 3. Draw Players with Tracking IDs, Team Colors & Confidence %
    closestFrame.players?.forEach(player => {
      const { x1, y1, x2, y2, tracking_id, team, confidence } = player;
      if (x1 === undefined) return;

      const width = x2 - x1;
      const height = y2 - y1;

      // Color coding based on assigned team
      let boxColor = '#3b82f6'; // Default Blue
      if (team === 1) boxColor = '#ef4444'; // Team 1 Red
      if (team === 2) boxColor = '#10b981'; // Team 2 Green

      const confText = confidence !== undefined ? `${(confidence * 100).toFixed(0)}%` : 'N/A';
      const label = `ID:${tracking_id ?? '?'} | T:${team ?? '?'} | ${confText}`;

      ctx.save();
      ctx.lineWidth = 2;
      ctx.strokeStyle = boxColor;

      // Highlight low confidence detections (< 40%) using dashed lines
      if (confidence !== undefined && confidence < 0.4) {
        ctx.setLineDash([4, 4]);
      } else {
        ctx.setLineDash([]);
      }

      ctx.strokeRect(x1, y1, width, height);

      // Render compact label badge above player bounding box
      ctx.font = 'bold 11px monospace';
      const textWidth = ctx.measureText(label).width;

      ctx.fillStyle = boxColor;
      ctx.fillRect(x1, y1 - 20, textWidth + 6, 20);

      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, x1 + 3, y1 - 5);
      ctx.restore();
    });

    animationRef.current = requestAnimationFrame(drawBoxesForCurrentTime);
  };

  useEffect(() => {
    if ((status === "done" || trackedFrames.length > 0) && visualVideoRef.current) {
      animationRef.current = requestAnimationFrame(drawBoxesForCurrentTime);
    }
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [status, trackedFrames]);

  return (
    <div className="w-full text-left">
      {!file ? (
        <div
          className={`border-2 border-dashed rounded-lg p-10 text-center transition-colors ${
            isDragging ? 'border-black bg-gray-50' : 'border-gray-300 hover:border-gray-400'
          }`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <div className="flex justify-center mb-4 text-gray-400">
            <svg className="w-10 h-10" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"></path></svg>
          </div>
          <p className="text-sm font-medium text-gray-700 mb-1">Upload a video for Socket.IO Streaming Analysis</p>
          <p className="text-xs text-gray-500 mb-6">Real-Time WebSockets Streaming (FFmpeg + OD + Team + Re-ID + Tracker)</p>
          
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileChange}
            className="hidden"
            accept="video/*"
          />
          <Button variant="outline" onClick={() => fileInputRef.current?.click()} className="mx-auto">
            Browse Videos
          </Button>
        </div>
      ) : (
        <div className="flex flex-col xl:flex-row gap-6 items-start">

          {/* Video Container */}
          <div className="w-full xl:w-1/2 flex flex-col gap-4">

            <div className={isFullscreen
              ? "fixed inset-0 z-[100] bg-black/95 flex items-center justify-center p-6"
              : "relative rounded-lg overflow-hidden border border-gray-200 shadow-sm bg-black flex items-center justify-center min-h-[300px]"
            }>

              <div className={`relative inline-block ${isFullscreen ? 'w-auto max-w-full max-h-full' : 'w-full'}`}>

                <video
                  ref={visualVideoRef}
                  src={videoUrl}
                  className={`block ${isFullscreen ? 'max-h-[90vh] w-auto' : 'w-full h-auto'}`}
                  controls={trackedFrames.length > 0}
                  controlsList="nofullscreen"
                  onPlay={() => {
                    if (animationRef.current) cancelAnimationFrame(animationRef.current);
                    animationRef.current = requestAnimationFrame(drawBoxesForCurrentTime);
                  }}
                />

                <canvas
                  ref={canvasRef}
                  className="absolute top-0 left-0 w-full h-full pointer-events-none"
                />

                {trackedFrames.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setIsFullscreen(!isFullscreen)}
                    className={`absolute z-20 bg-black/70 hover:bg-black text-white rounded-md transition-colors shadow-md backdrop-blur-sm border border-gray-600 cursor-pointer ${
                      isFullscreen ? "top-4 right-4 p-3" : "top-2 right-2 p-2"
                    }`}
                    title={isFullscreen ? "Close fullscreen" : "View fullscreen"}
                  >
                    {isFullscreen ? (
                      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12"></path></svg>
                    ) : (
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4"></path></svg>
                    )}
                  </button>
                )}
              </div>
            </div>

            {!isFullscreen && (
              <>
                <div className="flex gap-2">
                  <Button variant="outline" onClick={handleClear} disabled={status === "processing"} className="flex-1">
                    Clear
                  </Button>
                  <Button
                    variant="primary"
                    onClick={handleRunPipeline}
                    disabled={status === "processing"}
                    className="flex-1 bg-indigo-600 hover:bg-indigo-700 border-indigo-700 text-white"
                  >
                    {status === "processing" ? 'Streaming...' : 'Run Socket Pipeline'}
                  </Button>
                </div>

                {error && (
                  <div className="p-3 text-sm text-red-600 bg-red-50 rounded-md border border-red-100">
                    {error}
                  </div>
                )}
              </>
            )}
          </div>

          {/* Real-time Status & Console Output */}
          <div className="w-full xl:w-1/2">
            <div className="bg-gray-900 rounded-lg p-4 flex flex-col h-[400px]">
              <div className="flex justify-between items-center mb-2 pb-2 border-b border-gray-700 shrink-0">
                <span className="text-xs font-mono text-gray-400">WebSocket Live Stream Console</span>
                {trackedFrames.length > 0 && (
                  <span className="text-xs font-mono text-green-400">
                    Streamed {trackedFrames.length} {totalFrames ? `/ ${totalFrames}` : ''} Frames {processingTime && `• ${processingTime}s`}
                  </span>
                )}
              </div>

              <div className="flex-1 overflow-y-auto relative custom-scrollbar flex flex-col justify-center items-center p-6 text-center">

                {status === "idle" && (
                  <span className="text-gray-600 font-mono text-sm">Click 'Run Socket Pipeline' to start streaming</span>
                )}

                {status === "processing" && (
                  <div className="flex flex-col items-center gap-4 w-full">
                    <div className="w-8 h-8 border-4 border-gray-600 border-t-indigo-500 rounded-full animate-spin"></div>
                    <span className="text-indigo-400 font-mono text-sm font-semibold">{progressMsg}</span>
                    <span className="text-gray-500 font-mono text-xs max-w-xs mt-1">
                      Frames are being streamed sequentially over Socket.IO.
                    </span>

                    {/* Real-time frame counter visualization with Team Assignment Badge & Object Stats */}
                    {trackedFrames.length > 0 && (
                      <div className="bg-black/50 p-3 rounded-md w-full text-left overflow-y-auto custom-scrollbar max-h-[150px] mt-2 border border-gray-800">
                        <div className="flex justify-between items-center mb-1">
                          <span className="text-[11px] font-mono text-indigo-300">
                            Frame #{trackedFrames[trackedFrames.length - 1]?.frame_number} | Players: {trackedFrames[trackedFrames.length - 1]?.players?.length || 0}
                          </span>
                          {TEAM_ASSIGNMENT_INTERVAL > 0 &&
                           trackedFrames[trackedFrames.length - 1]?.frame_number % TEAM_ASSIGNMENT_INTERVAL === 0 && (
                            <span className="text-[10px] bg-yellow-500/20 text-yellow-400 px-2 py-0.5 rounded font-mono border border-yellow-500/30">
                              Team Assignment Triggered
                            </span>
                          )}
                        </div>
                        <pre className="text-[10px] font-mono text-gray-400 whitespace-pre-wrap break-words mt-1">
                          {formatSampleJson(trackedFrames[trackedFrames.length - 1])}
                        </pre>
                      </div>
                    )}
                  </div>
                )}

                {status === "done" && (
                  <div className="flex flex-col items-center gap-3 w-full h-full justify-start mt-2">
                    <div className="w-10 h-10 bg-green-500/20 text-green-400 rounded-full flex items-center justify-center">
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M5 13l4 4L19 7"></path></svg>
                    </div>
                    <h3 className="text-green-400 font-bold text-base">Streaming Completed</h3>
                    <p className="text-gray-400 text-xs">Play the video to review live bounding boxes, confidences, and ball repair.</p>

                    <div className="bg-black/50 p-4 rounded-md w-full text-left overflow-y-auto custom-scrollbar max-h-[200px]">
                      <p className="text-xs text-gray-500 mb-2 sticky top-0">Sample Frame (Frame 1):</p>
                      <pre className="text-[10px] font-mono text-gray-300 whitespace-pre-wrap break-words">
                        {formatSampleJson(trackedFrames[0])}
                      </pre>
                    </div>
                  </div>
                )}

              </div>
            </div>
          </div>

        </div>
      )}
    </div>
  );
}