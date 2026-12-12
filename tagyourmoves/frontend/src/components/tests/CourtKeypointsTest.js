"use client";

import { useState, useRef, useEffect } from 'react';
import Button from '@/components/ui/Button';

const COURT_MS_URL = 'http://localhost:8005/map';
const EXTRACTION_FPS = 3;

// NBA Court Dimensions (meters)
const COURT_LENGTH = 28.65;
const COURT_WIDTH = 15.24;

// --- 3x3 Matrix Math Helpers for Inverse Homography (Court Meters -> Image Pixels) ---
function invert3x3(m) {
  const [
    [a, b, c],
    [d, e, f],
    [g, h, i]
  ] = m;

  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;

  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;

  const invDet = 1.0 / det;
  return [
    [A * invDet, D * invDet, G * invDet],
    [B * invDet, E * invDet, H * invDet],
    [C * invDet, F * invDet, I * invDet]
  ];
}

function projectPoint(matrix, x, y) {
  const w = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2];
  if (Math.abs(w) < 1e-9) return null;
  const px = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / w;
  const py = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / w;
  return { x: px, y: py };
}

function classifyCourtZone(x, y) {
  if (x < 0 || x > COURT_LENGTH || y < 0 || y > COURT_WIDTH) {
    return 'out_of_bounds';
  }
  const inCornerStrip =
    (x <= 4.27 || x >= 24.38) && (y <= 0.914 || y >= COURT_WIDTH - 0.914);
  if (inCornerStrip) return '3pt';

  const distLeftHoop = Math.hypot(x - 1.575, y - 7.62);
  const distRightHoop = Math.hypot(x - 27.075, y - 7.62);
  return Math.min(distLeftHoop, distRightHoop) >= 7.24 ? '3pt' : '2pt';
}

export default function CourtKeypointsTest() {
  const [file, setFile] = useState(null);
  const [mediaType, setMediaType] = useState(null); // 'image' | 'video'
  const [mediaUrl, setMediaUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  // Request Config
  const [cameraMode, setCameraMode] = useState('moving');
  const [confThreshold, setConfThreshold] = useState(0.5);
  const [frameNumber, setFrameNumber] = useState(1);

  // Pipeline States
  const [status, setStatus] = useState('idle'); // idle, processing, done, error
  const [progressMsg, setProgressMsg] = useState('');
  const [mappedFrames, setMappedFrames] = useState([]);
  const [activeFrameData, setActiveFrameData] = useState(null);
  const [clickedProbe, setClickedProbe] = useState(null);
  const [stats, setStats] = useState({ total: 0, fresh: 0, carried: 0, lost: 0 });
  const [error, setError] = useState(null);
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Refs
  const fileInputRef = useRef(null);
  const imageRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const animationRef = useRef(null);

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
    const isImage = selectedFile.type.startsWith('image/');
    const isVideo = selectedFile.type.startsWith('video/');

    if (!isImage && !isVideo) {
      setError('Please select a valid image (JPG/PNG) or video (MP4/WebM) file.');
      return;
    }

    setFile(selectedFile);
    setMediaType(isImage ? 'image' : 'video');
    setMediaUrl(URL.createObjectURL(selectedFile));
    setMappedFrames([]);
    setActiveFrameData(null);
    setClickedProbe(null);
    setStats({ total: 0, fresh: 0, carried: 0, lost: 0 });
    setStatus('idle');
    setError(null);
    setIsFullscreen(false);
  };

  // --- Send Single Image or Video Frames to POST /map ---
  const handleRunMapper = async () => {
    if (!file || !mediaUrl) return;

    setStatus('processing');
    setError(null);
    setMappedFrames([]);
    setClickedProbe(null);

    try {
      if (mediaType === 'image') {
        setProgressMsg('Sending image to http://localhost:8005/map...');

        const formData = new FormData();
        formData.append('image', file, file.name);
        formData.append('frame_number', frameNumber.toString());
        formData.append('timestamp_ms', ((frameNumber - 1) * 33.3).toFixed(1));
        formData.append('camera_mode', cameraMode);
        formData.append('conf_threshold', confThreshold.toString());

        const response = await fetch(COURT_MS_URL, {
          method: 'POST',
          body: formData,
        });

        if (!response.ok) {
          const errText = await response.text();
          throw new Error(`Court Mapper failed (${response.status}): ${errText}`);
        }

        const mappingData = await response.json();
        setMappedFrames([mappingData]);
        setActiveFrameData(mappingData);
        setStats({
          total: 1,
          fresh: mappingData.status === 'fresh' ? 1 : 0,
          carried: mappingData.status === 'carried_over' ? 1 : 0,
          lost: mappingData.status === 'lost' ? 1 : 0,
        });
        setFrameNumber((prev) => prev + 1);
        setStatus('done');
        setProgressMsg('Image mapped successfully!');
      } else {
        // Video mode: extract frames and send sequentially
        const hiddenVideo = document.createElement('video');
        hiddenVideo.src = mediaUrl;
        hiddenVideo.muted = true;
        hiddenVideo.playsInline = true;

        await new Promise((resolve) => {
          hiddenVideo.onloadedmetadata = resolve;
        });

        const duration = hiddenVideo.duration;
        const interval = 1 / EXTRACTION_FPS;
        let currentTime = 0;

        const hiddenCanvas = document.createElement('canvas');
        hiddenCanvas.width = hiddenVideo.videoWidth;
        hiddenCanvas.height = hiddenVideo.videoHeight;
        const ctx = hiddenCanvas.getContext('2d');

        const results = [];
        let fNum = 1;
        let freshCount = 0;
        let carriedCount = 0;
        let lostCount = 0;

        while (currentTime <= duration) {
          setProgressMsg(`Mapping court: Frame ${fNum} (${Math.round(currentTime)}s)`);

          hiddenVideo.currentTime = currentTime;
          await new Promise((resolve) => {
            hiddenVideo.onseeked = resolve;
          });

          ctx.drawImage(hiddenVideo, 0, 0, hiddenCanvas.width, hiddenCanvas.height);

          const blob = await new Promise((resolve) => {
            hiddenCanvas.toBlob(resolve, 'image/jpeg', 0.85);
          });

          const formData = new FormData();
          formData.append('image', blob, `frame_${fNum}.jpg`);
          formData.append('frame_number', fNum.toString());
          formData.append('timestamp_ms', Math.round(currentTime * 1000).toString());
          formData.append('camera_mode', cameraMode);
          formData.append('conf_threshold', confThreshold.toString());

          const response = await fetch(COURT_MS_URL, {
            method: 'POST',
            body: formData,
          });

          if (!response.ok) {
            const errText = await response.text();
            throw new Error(`Court Mapper failed at frame ${fNum} (${response.status}): ${errText}`);
          }

          const mappingData = await response.json();
          results.push(mappingData);

          if (mappingData.status === 'fresh') freshCount++;
          else if (mappingData.status === 'carried_over') carriedCount++;
          else lostCount++;

          currentTime += interval;
          fNum++;
        }

        setStats({ total: results.length, fresh: freshCount, carried: carriedCount, lost: lostCount });
        setMappedFrames(results);
        setActiveFrameData(results[0] || null);
        setStatus('done');
        setProgressMsg('Video mapping completed!');
      }
    } catch (err) {
      setError(err.message || 'Court mapping execution failed.');
      setStatus('error');
    }
  };

  const handleClear = () => {
    setFile(null);
    setMediaType(null);
    setMediaUrl(null);
    setMappedFrames([]);
    setActiveFrameData(null);
    setClickedProbe(null);
    setFrameNumber(1);
    setStatus('idle');
    setError(null);
    setIsFullscreen(false);
    if (fileInputRef.current) fileInputRef.current.value = '';
    if (animationRef.current) cancelAnimationFrame(animationRef.current);
  };

  // --- Interactive Click Probe: Pixel -> NBA Court Meters & Zone ---
  const handleCanvasClick = (e) => {
    if (status !== 'done' || !activeFrameData?.homography_matrix || !canvasRef.current) return;

    const rect = canvasRef.current.getBoundingClientRect();
    const scaleX = canvasRef.current.width / rect.width;
    const scaleY = canvasRef.current.height / rect.height;

    const clickPxX = (e.clientX - rect.left) * scaleX;
    const clickPxY = (e.clientY - rect.top) * scaleY;

    const courtPt = projectPoint(activeFrameData.homography_matrix, clickPxX, clickPxY);
    if (!courtPt) return;

    setClickedProbe({
      pxX: clickPxX,
      pxY: clickPxY,
      courtX: courtPt.x,
      courtY: courtPt.y,
      zone: classifyCourtZone(courtPt.x, courtPt.y),
    });
  };

  // --- Render Court Overlay on Canvas ---
  const renderOverlayFrame = (frameData) => {
    const canvas = canvasRef.current;
    if (!canvas || !frameData) return;

    if (mediaType === 'image' && imageRef.current) {
      const img = imageRef.current;
      if (img.naturalWidth > 0 && canvas.width !== img.naturalWidth) {
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
      }
    } else if (mediaType === 'video' && videoRef.current) {
      const vid = videoRef.current;
      if (vid.videoWidth > 0 && canvas.width !== vid.videoWidth) {
        canvas.width = vid.videoWidth;
        canvas.height = vid.videoHeight;
      }
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Status Badge
    const statusColors = {
      fresh: '#10b981',
      carried_over: '#f59e0b',
      lost: '#ef4444',
    };
    const badgeColor = statusColors[frameData.status] || '#6b7280';
    const badgeText = `${frameData.status.toUpperCase()} | KPs: ${frameData.num_keypoints_used} | Conf: ${(frameData.confidence * 100).toFixed(0)}%`;

    ctx.font = 'bold 20px monospace';
    const textW = ctx.measureText(badgeText).width;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.78)';
    ctx.fillRect(16, 16, textW + 24, 36);
    ctx.fillStyle = badgeColor;
    ctx.fillRect(16, 16, 6, 36);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(badgeText, 30, 41);

    // Project NBA Court Lines via Inverse Homography
    if (frameData.court_detected && frameData.homography_matrix) {
      const invH = invert3x3(frameData.homography_matrix);
      if (invH) {
        const drawLine = (x1, y1, x2, y2, color = 'rgba(16, 185, 129, 0.9)', width = 3) => {
          const p1 = projectPoint(invH, x1, y1);
          const p2 = projectPoint(invH, x2, y2);
          if (!p1 || !p2) return;
          ctx.beginPath();
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.stroke();
        };

        const drawPoly = (pts, color = 'rgba(245, 158, 11, 0.9)', width = 2.5) => {
          ctx.beginPath();
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          let started = false;
          pts.forEach(([cx, cy]) => {
            const p = projectPoint(invH, cx, cy);
            if (!p) return;
            if (!started) {
              ctx.moveTo(p.x, p.y);
              started = true;
            } else {
              ctx.lineTo(p.x, p.y);
            }
          });
          ctx.stroke();
        };

        // 1. Court Perimeter & Half-Court
        drawLine(0, 0, COURT_LENGTH, 0);
        drawLine(COURT_LENGTH, 0, COURT_LENGTH, COURT_WIDTH);
        drawLine(COURT_LENGTH, COURT_WIDTH, 0, COURT_WIDTH);
        drawLine(0, COURT_WIDTH, 0, 0);
        drawLine(14.325, 0, 14.325, COURT_WIDTH, 'rgba(255, 255, 255, 0.8)', 2.5);

        // 2. Left & Right Paint Boxes
        drawLine(0, 5.18, 5.79, 5.18, 'rgba(59, 130, 246, 0.95)');
        drawLine(5.79, 5.18, 5.79, 10.06, 'rgba(59, 130, 246, 0.95)');
        drawLine(5.79, 10.06, 0, 10.06, 'rgba(59, 130, 246, 0.95)');

        drawLine(COURT_LENGTH, 5.18, 22.86, 5.18, 'rgba(59, 130, 246, 0.95)');
        drawLine(22.86, 5.18, 22.86, 10.06, 'rgba(59, 130, 246, 0.95)');
        drawLine(22.86, 10.06, COURT_LENGTH, 10.06, 'rgba(59, 130, 246, 0.95)');

        // 3. Left & Right 3-Point Arcs
        drawLine(0, 0.914, 4.27, 0.914, 'rgba(245, 158, 11, 0.95)');
        drawLine(0, 14.326, 4.27, 14.326, 'rgba(245, 158, 11, 0.95)');
        const leftArc = [];
        for (let deg = -68; deg <= 68; deg += 4) {
          const rad = (deg * Math.PI) / 180;
          leftArc.push([1.575 + 7.24 * Math.cos(rad), 7.62 + 7.24 * Math.sin(rad)]);
        }
        drawPoly(leftArc);

        drawLine(COURT_LENGTH, 0.914, 24.38, 0.914, 'rgba(245, 158, 11, 0.95)');
        drawLine(COURT_LENGTH, 14.326, 24.38, 14.326, 'rgba(245, 158, 11, 0.95)');
        const rightArc = [];
        for (let deg = 112; deg <= 248; deg += 4) {
          const rad = (deg * Math.PI) / 180;
          rightArc.push([27.075 + 7.24 * Math.cos(rad), 7.62 + 7.24 * Math.sin(rad)]);
        }
        drawPoly(rightArc);

        // 4. Hoops
        [
          { x: 1.575, y: 7.62 },
          { x: 27.075, y: 7.62 },
        ].forEach((hoop) => {
          const p = projectPoint(invH, hoop.x, hoop.y);
          if (p && p.x >= 0 && p.x <= canvas.width && p.y >= 0 && p.y <= canvas.height) {
            ctx.beginPath();
            ctx.arc(p.x, p.y, 7, 0, 2 * Math.PI);
            ctx.fillStyle = '#ec4899';
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        });
      }
    }

    // Clicked Coordinate Probe
    if (clickedProbe) {
      ctx.beginPath();
      ctx.arc(clickedProbe.pxX, clickedProbe.pxY, 8, 0, 2 * Math.PI);
      ctx.fillStyle = '#06b6d4';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.stroke();

      const probeLabel = `(${clickedProbe.courtX.toFixed(2)}m, ${clickedProbe.courtY.toFixed(2)}m) [${clickedProbe.zone}]`;
      ctx.font = 'bold 18px monospace';
      const pw = ctx.measureText(probeLabel).width;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.85)';
      ctx.fillRect(clickedProbe.pxX + 12, clickedProbe.pxY - 22, pw + 14, 28);
      ctx.fillStyle = '#22d3ee';
      ctx.fillText(probeLabel, clickedProbe.pxX + 19, clickedProbe.pxY - 3);
    }
  };

  // Sync loop for video or single draw for image
  useEffect(() => {
    if (status !== 'done' || mappedFrames.length === 0) return;

    if (mediaType === 'image') {
      renderOverlayFrame(mappedFrames[0]);
      return;
    }

    const syncVideoLoop = () => {
      if (!videoRef.current) return;
      const currentMs = videoRef.current.currentTime * 1000;
      let closestFrame = mappedFrames[0];
      let minDiff = Math.abs(closestFrame.timestamp_ms - currentMs);

      for (let i = 1; i < mappedFrames.length; i++) {
        const diff = Math.abs(mappedFrames[i].timestamp_ms - currentMs);
        if (diff < minDiff) {
          minDiff = diff;
          closestFrame = mappedFrames[i];
        }
      }

      if (activeFrameData?.frame_number !== closestFrame.frame_number) {
        setActiveFrameData(closestFrame);
      }
      renderOverlayFrame(closestFrame);
      animationRef.current = requestAnimationFrame(syncVideoLoop);
    };

    animationRef.current = requestAnimationFrame(syncVideoLoop);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [status, mediaType, mappedFrames, clickedProbe, isFullscreen]);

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
            <svg className="w-10 h-10" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
            </svg>
          </div>
          <p className="text-sm font-medium text-gray-700 mb-1">
            Upload a court image (or video) to test Court Keypoints Mapper
          </p>
          <p className="text-xs text-gray-500 mb-6">
            Sends POST /map to http://localhost:8005/map (JPG, PNG, WebP, MP4)
          </p>

          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileChange}
            className="hidden"
            accept="image/*,video/*"
          />
          <Button variant="outline" onClick={() => fileInputRef.current?.click()} className="mx-auto">
            Browse Image / Video
          </Button>
        </div>
      ) : (
        <div className="flex flex-col xl:flex-row gap-6 items-start">
          {/* Media + Canvas Projection Column */}
          <div className="w-full xl:w-1/2 flex flex-col gap-4">
            <div
              className={
                isFullscreen
                  ? 'fixed inset-0 z-[100] bg-black/95 flex items-center justify-center p-6'
                  : 'relative rounded-lg overflow-hidden border border-gray-200 shadow-sm bg-black flex items-center justify-center min-h-[300px]'
              }
            >
              <div className={`relative inline-block ${isFullscreen ? 'w-auto max-w-full max-h-full' : 'w-full'}`}>
                {mediaType === 'image' ? (
                  <img
                    ref={imageRef}
                    src={mediaUrl}
                    alt="Court frame"
                    onLoad={() => {
                      if (status === 'done' && mappedFrames[0]) renderOverlayFrame(mappedFrames[0]);
                    }}
                    className={`block ${isFullscreen ? 'max-h-[90vh] w-auto' : 'w-full h-auto'}`}
                  />
                ) : (
                  <video
                    ref={videoRef}
                    src={mediaUrl}
                    className={`block ${isFullscreen ? 'max-h-[90vh] w-auto' : 'w-full h-auto'}`}
                    controls={status === 'done'}
                    controlsList="nofullscreen"
                  />
                )}

                <canvas
                  ref={canvasRef}
                  onClick={handleCanvasClick}
                  title={status === 'done' ? 'Click anywhere on the court to project pixels to NBA meters' : ''}
                  className={`absolute top-0 left-0 w-full h-full ${
                    status === 'done' ? 'cursor-crosshair' : 'pointer-events-none'
                  }`}
                />

                {status === 'done' && (
                  <button
                    type="button"
                    onClick={() => setIsFullscreen(!isFullscreen)}
                    className={`absolute z-20 bg-black/70 hover:bg-black text-white rounded-md transition-colors shadow-md backdrop-blur-sm border border-gray-600 cursor-pointer ${
                      isFullscreen ? 'top-4 right-4 p-3' : 'top-2 right-2 p-2'
                    }`}
                    title={isFullscreen ? 'Close fullscreen' : 'View fullscreen'}
                  >
                    {isFullscreen ? (
                      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12" />
                      </svg>
                    ) : (
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4" />
                      </svg>
                    )}
                  </button>
                )}
              </div>
            </div>

            {!isFullscreen && (
              <>
                {/* Mapper Parameters */}
                <div className="grid grid-cols-2 gap-3 p-3 bg-gray-50 rounded-md border border-gray-200 text-xs">
                  <div>
                    <label className="block font-medium text-gray-700 mb-1">Camera Mode</label>
                    <select
                      value={cameraMode}
                      onChange={(e) => setCameraMode(e.target.value)}
                      disabled={status === 'processing'}
                      className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-gray-800"
                    >
                      <option value="moving">moving (15-frame carry-over)</option>
                      <option value="static">static (lock first valid)</option>
                    </select>
                  </div>
                  <div>
                    <label className="block font-medium text-gray-700 mb-1">
                      Conf Threshold: <span className="font-mono">{confThreshold}</span>
                    </label>
                    <input
                      type="range"
                      min="0.1"
                      max="0.9"
                      step="0.05"
                      value={confThreshold}
                      onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                      disabled={status === 'processing'}
                      className="w-full mt-1.5"
                    />
                  </div>
                </div>

                <div className="flex gap-2">
                  <Button
                    variant="outline"
                    onClick={handleClear}
                    disabled={status === 'processing'}
                    className="flex-1"
                  >
                    Clear
                  </Button>
                  <Button
                    variant="primary"
                    onClick={handleRunMapper}
                    disabled={status === 'processing'}
                    className="flex-1 bg-emerald-600 hover:bg-emerald-700 border-emerald-700 text-white"
                  >
                    {status === 'processing'
                      ? 'Mapping...'
                      : mediaType === 'image'
                      ? 'Map Image'
                      : 'Map Video Frames'}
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

          {/* Status & Contract JSON Column */}
          <div className="w-full xl:w-1/2">
            <div className="bg-gray-900 rounded-lg p-4 flex flex-col h-[460px]">
              <div className="flex justify-between items-center mb-2 pb-2 border-b border-gray-700 shrink-0">
                <span className="text-xs font-mono text-gray-400">CourtMapping Status (Port 8005)</span>
                {status === 'done' && (
                  <div className="flex gap-2 text-xs font-mono">
                    <span className="text-emerald-400">Fresh: {stats.fresh}</span>
                    <span className="text-amber-400">Carried: {stats.carried}</span>
                    <span className="text-red-400">Lost: {stats.lost}</span>
                  </div>
                )}
              </div>

              <div className="flex-1 overflow-y-auto relative custom-scrollbar flex flex-col justify-center items-center p-4 text-center">
                {status === 'idle' && (
                  <span className="text-gray-500 font-mono text-sm">
                    Click &apos;{mediaType === 'image' ? 'Map Image' : 'Map Video Frames'}&apos; to send request to Port 8005
                  </span>
                )}

                {status === 'processing' && (
                  <div className="flex flex-col items-center gap-4">
                    <div className="w-8 h-8 border-4 border-gray-600 border-t-emerald-500 rounded-full animate-spin"></div>
                    <span className="text-emerald-400 font-mono text-sm font-semibold">{progressMsg}</span>
                  </div>
                )}

                {status === 'done' && (
                  <div className="flex flex-col items-center gap-3 w-full h-full justify-start">
                    <div className="flex items-center justify-between w-full bg-gray-800/80 px-3 py-2 rounded border border-gray-700 text-xs font-mono">
                      <span className="text-gray-300">
                        Frame: <strong className="text-white">#{activeFrameData?.frame_number}</strong>
                      </span>
                      <span className="text-gray-400">
                        Click court on {mediaType} to inspect (x, y) meters
                      </span>
                    </div>

                    {clickedProbe && (
                      <div className="w-full bg-cyan-950/60 border border-cyan-800 rounded px-3 py-2 text-left text-xs font-mono text-cyan-300">
                        Probe &rarr; NBA Court: <strong>({clickedProbe.courtX.toFixed(2)}m, {clickedProbe.courtY.toFixed(2)}m)</strong> | Zone: <strong className="uppercase">{clickedProbe.zone}</strong>
                      </div>
                    )}

                    <div className="bg-black/60 p-4 rounded-md w-full text-left overflow-y-auto custom-scrollbar flex-1 border border-gray-800">
                      <p className="text-xs text-gray-500 mb-2 sticky top-0 bg-black/80 py-1">
                        CourtMapping JSON Contract:
                      </p>
                      <pre className="text-[11px] font-mono text-gray-300 whitespace-pre-wrap break-words">
                        {JSON.stringify(activeFrameData || mappedFrames[0], null, 2)}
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