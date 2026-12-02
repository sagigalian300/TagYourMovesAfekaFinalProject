/**
 * @fileoverview HTTP controller handling legacy or batch video analysis requests.
 * Validates incoming upload metadata and extraction parameters using shared validators,
 * delegates processing to the analysis service, and formats the HTTP response.
 */

import { NextFunction, Request, Response } from 'express';
import { promises as fs } from 'fs';
import { HttpError } from '../middlewares/error.middleware';
import { analyzeVideoStreaming } from '../services/analyze.service';
import { Frame } from '../types';
import { logger } from '../utils/logger';
import {
  parseTargetFps,
  parseTeamAssignmentInterval,
} from '../utils/validators';

/**
 * Handles `POST /api/analyze/video` requests over standard HTTP.
 * Extracts uploaded video file parameters, runs the streaming pipeline,
 * and collects tracked frames to return a final JSON payload.
 *
 * @param req Express request containing the uploaded `video` file and parameters.
 * @param res Express response returning the full analysis JSON.
 * @param next Express next function forwarding errors to the centralized handler.
 */
export async function handleAnalyzeVideo(
  req: Request,
  res: Response,
  next: NextFunction,
): Promise<void> {
  try {
    if (!req.file) {
      throw new HttpError(
        400,
        "Missing video file. Upload a file under the 'video' field.",
      );
    }

    let fps: number;
    try {
      const rawFps = req.body?.fps ?? req.query?.fps;
      fps = parseTargetFps(rawFps);
    } catch (validationErr) {
      await fs.rm(req.file.path, { force: true });
      throw validationErr;
    }

    const teamAssignmentInterval = parseTeamAssignmentInterval(
      req.body.teamAssignmentInterval ??
        req.body.team_assignment_interval ??
        req.query.teamAssignmentInterval,
    );

    logger.info('Controller', 'Received request to analyze video', {
      fps,
      teamAssignmentInterval,
    });

    const trackedFrames: Frame[] = [];

    const result = await analyzeVideoStreaming(
      req.file.path,
      fps,
      teamAssignmentInterval,
      (trackedFrame: Frame) => {
        trackedFrames.push(trackedFrame);
      },
    );

    res.status(200).json({
      session_id: result.sessionId,
      fps,
      total_frames: result.totalFrames,
      trackedFrames,
    });
  } catch (err) {
    next(err);
  }
}