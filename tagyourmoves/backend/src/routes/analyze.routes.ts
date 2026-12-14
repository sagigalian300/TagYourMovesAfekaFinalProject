/**
 * @fileoverview Express routing for video analysis and uploads.
 */

import { Router } from 'express';
import multer from 'multer';
import path from 'path';
import { config } from '../config';
import { handleAnalyzeVideo } from '../controllers/analyze.controller';
import { handleUploadVideo } from '../controllers/upload.controller';

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    cb(null, config.storage.tempDir);
  },
  filename: (_req, file, cb) => {
    const uniqueSuffix = `${Date.now()}-${Math.round(Math.random() * 1e9)}`;
    const ext = path.extname(file.originalname);
    cb(null, `upload-${uniqueSuffix}${ext}`);
  },
});

const upload = multer({ storage });

export const analyzeRouter = Router();

// Endpoint 1: Legacy HTTP Analyze (Optional)
analyzeRouter.post('/video', upload.single('video'), handleAnalyzeVideo);

// Endpoint 2: Upload Video File for WebSocket Pipeline (Returns videoPath)
analyzeRouter.post('/upload', upload.single('video'), handleUploadVideo);