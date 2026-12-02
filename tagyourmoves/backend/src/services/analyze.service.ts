/**
 * @fileoverview Core video analysis orchestration service.
 * Coordinates frame extraction, bounded-concurrency stateless inference,
 * dynamic team assignment on occlusion risk, sequential stateful tracking,
 * and guaranteed resource cleanup.
 */

import { randomUUID } from 'crypto';
import pLimit from 'p-limit';
import path from 'path';
import { detectObjectsInFrame } from '../clients/detection.client';
import { extractPlayerSignatures } from '../clients/signature.client';
import { assignPlayerTeams } from '../clients/team-assignment.client';
import { deleteTrackerSession, trackFrame } from '../clients/tracker.client';
import { config } from '../config';
import { ExtractedFrame, Frame, Player, VideoAnalysisResponse } from '../types';
import { cleanupSessionFiles, extractFrames } from '../utils/ffmpeg';
import { logger } from '../utils/logger';

/**
 * Computes the Intersection over Union (IoU) metric between two player bounding boxes.
 *
 * @param playerA First player object containing bounding box coordinates.
 * @param playerB Second player object containing bounding box coordinates.
 * @return Computed IoU score ranging from 0.0 to 1.0.
 */
function calculateIoU(playerA: Player, playerB: Player): number {
  const xLeft = Math.max(playerA.x1, playerB.x1);
  const yTop = Math.max(playerA.y1, playerB.y1);
  const xRight = Math.min(playerA.x2, playerB.x2);
  const yBottom = Math.min(playerA.y2, playerB.y2);

  if (xRight < xLeft || yBottom < yTop) {
    return 0.0;
  }

  const intersectionArea = (xRight - xLeft) * (yBottom - yTop);
  const areaA = (playerA.x2 - playerA.x1) * (playerA.y2 - playerA.y1);
  const areaB = (playerB.x2 - playerB.x1) * (playerB.y2 - playerB.y1);

  return intersectionArea / (areaA + areaB - intersectionArea + 1e-6);
}

/**
 * Evaluates whether any pair of player bounding boxes in the frame overlap
 * above a specified IoU threshold.
 *
 * @param players List of detected players in the frame.
 * @param iouThreshold Minimum IoU score required to signal an occlusion risk. Defaults to 0.15.
 * @return True if at least two players overlap beyond the threshold.
 */
function hasPlayerOcclusionRisk(
  players: Player[],
  iouThreshold = 0.15,
): boolean {
  for (let i = 0; i < players.length; i++) {
    for (let j = i + 1; j < players.length; j++) {
      if (calculateIoU(players[i], players[j]) > iouThreshold) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Runs the stateless inference stages (object detection followed by optional team assignment
 * and player Re-ID signature extraction) for a single extracted frame.
 *
 * @param extractedFrame Metadata and disk path of the extracted frame image.
 * @param isFirstFrame Whether this is the first frame in the session sequence.
 * @param wasPreviousFrameOccluded Whether the preceding frame encountered player occlusion.
 * @return A promise resolving to an object containing the enriched Frame and its occlusion status.
 */
async function processFrameStateless(
  extractedFrame: ExtractedFrame,
  isFirstFrame: boolean,
  wasPreviousFrameOccluded: boolean,
  teamAssignmentInterval: number,
): Promise<{ enrichedFrame: Frame; isOccluded: boolean }> {
  // 1. Run object detection (and recieve: ball, players, referees, rim) 
  let currentFrame = await detectObjectsInFrame(extractedFrame);

  // 2. Determine occlusion risk and missing team criteria
  const isOccluded = hasPlayerOcclusionRisk(currentFrame.players);
  const hasUnassignedPlayer = currentFrame.players.some(
    (p) => p.team === null || p.team === undefined,
  );

  // 3. Dynamic interval check using validated HTTP parameter
  const isIntervalFrame =
    teamAssignmentInterval > 0 &&
    extractedFrame.frameNumber % teamAssignmentInterval === 0;

  // Trigger Team Assignment on first frame, interval, occlusion event, or missing team data
  const shouldRunTeamAssignment =
    isFirstFrame ||
    isIntervalFrame ||
    isOccluded ||
    wasPreviousFrameOccluded ||
    hasUnassignedPlayer;

  if (shouldRunTeamAssignment) {
    currentFrame = await assignPlayerTeams(
      extractedFrame.filePath,
      currentFrame,
    );
  }

  // 4. Extract player Re-ID signatures
  const enrichedFrame = await extractPlayerSignatures(
    extractedFrame.filePath,
    currentFrame,
  );

  return { enrichedFrame, isOccluded };
}

/**
 * Orchestrates the end-to-end analysis pipeline in a streaming fashion.
 * Emits each tracked frame immediately via a callback to ensure O(1) memory footprint.
 * Guarantees removal of temporary disk files and remote tracker session state.
 *
 * @param videoPath Absolute filesystem path to the uploaded video file.
 * @param fps Target frame rate at which to sample and analyze the video.
 * @param teamAssignmentInterval Frame interval for periodic team assignment.
 * @param onFrameProcessed Callback invoked sequentially for each fully tracked frame.
 * @return A promise resolving to the session ID and total frame count upon completion.
 * @throws Error if frame extraction yields no frames or any downstream service fails.
 */
export async function analyzeVideoStreaming(
  videoPath: string,
  fps: number,
  teamAssignmentInterval: number = 0,
  onFrameProcessed: (frame: Frame) => Promise<void> | void,
  signal?: AbortSignal,
): Promise<{ sessionId: string; totalFrames: number }> {
  if (teamAssignmentInterval === 0) {
    teamAssignmentInterval = 1;
    logger.warn(
      'Service',
      "User didn't provide teamAssignmentInterval, automatically running TeamAssignment on every frame",
      { teamAssignmentInterval },
    );
  }

  const sessionId = randomUUID();
  const sessionDir = path.join(config.storage.tempDir, sessionId);
  const limit = pLimit(config.pipeline.concurrencyLimit);

  try {
    const extractedFrames = await extractFrames(videoPath, sessionDir, fps);

    if (extractedFrames.length === 0) {
      throw new Error('No frames could be extracted from the uploaded video.');
    }

    // Sort extracted frames chronologically before processing
    extractedFrames.sort((a, b) => a.frameNumber - b.frameNumber);

    let wasPreviousFrameOccluded = false;
    logger.info('Service', `Starting pipeline execution for session ${sessionId}`);

    // Process frames in concurrency-bounded batches
    for (let i = 0; i < extractedFrames.length; i += config.pipeline.concurrencyLimit) {
      if (signal?.aborted) {
        logger.warn('Service', `Pipeline aborted mid-execution for session ${sessionId}`);
        break; 
      }

      const batch = extractedFrames.slice(i, i + config.pipeline.concurrencyLimit);

      // 1. Parallel stateless inference within the batch
      const batchResults = await Promise.all(
        batch.map((extractedFrame) =>
          limit(async () => {
            const isFirstFrame = extractedFrame.frameNumber === 0;
            return processFrameStateless(
              extractedFrame,
              isFirstFrame,
              wasPreviousFrameOccluded,
              teamAssignmentInterval,
            );
          }),
        ),
      );

      // 2. Sequential stateful tracking and immediate frame stream dispatch
      for (const res of batchResults) {
        const trackedFrame = await trackFrame(sessionId, res.enrichedFrame);

        // Stream frame out immediately without building a giant array in memory
        await onFrameProcessed(trackedFrame);

        wasPreviousFrameOccluded = res.isOccluded;
      }
    }

    logger.info('Service', `Pipeline execution completed for session ${sessionId}`);

    return {
      sessionId,
      totalFrames: extractedFrames.length,
    };
  } finally {
    await Promise.allSettled([
      cleanupSessionFiles(sessionDir, videoPath),
      deleteTrackerSession(sessionId).catch((err: unknown) => {
        logger.warn(
          'Service',
          `[Orchestrator] Failed to delete tracker session ${sessionId}:`,
          err,
        );
      }),
    ]);
  }
}