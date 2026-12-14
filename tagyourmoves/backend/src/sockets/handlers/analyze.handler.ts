/**
 * @fileoverview Socket.IO event handlers for basketball video analysis.
 * Manages streaming analysis requests, validates input parameters using shared utilities,
 * and streams tracked frame objects sequentially to the client over WebSocket.
 */

import { Socket } from 'socket.io';
import { analyzeVideoStreaming } from '../../services/analyze.service';
import { Frame } from '../../types';
import { logger } from '../../utils/logger';
import {
  parseTargetFps,
  parseTeamAssignmentInterval,
} from '../../utils/validators';
import { HttpError } from '../../middlewares/error.middleware';

/**
 * Interface representing the payload sent by the client to initiate video analysis.
 */
interface StartAnalysisPayload {
  videoPath: string;
  fps?: unknown;
  teamAssignmentInterval?: unknown;
}

/**
 * Registers all event listeners associated with video analysis for a connected socket.
 *
 * @param socket Active Socket.IO connection instance.
 */
export function registerAnalyzeHandlers(socket: Socket): void {

  // allows us to stop the analyze if client has disconnected
  const abortController = new AbortController();
  socket.on('disconnect', () => {
    logger.warn('AnalyzeSocket', `Client disconnected. Aborting pipeline for socket: ${socket.id}`);
    abortController.abort(); // raise the abort flag
  });

  socket.on(
    'start_analysis',
    async (
      payload: StartAnalysisPayload,
      ack?: (response: unknown) => void,
    ) => {
      const videoPath = payload?.videoPath;
      const rawFps = payload?.fps;
      const rawInterval = payload?.teamAssignmentInterval;

      try {
        if (!videoPath) {
          throw new HttpError(400, "Missing 'videoPath' parameter in payload.");
        }

        const fps = parseTargetFps(rawFps);
        const teamAssignmentInterval = parseTeamAssignmentInterval(rawInterval);

        logger.info('AnalyzeSocket', 'Initiating video analysis stream', {
          socketId: socket.id,
          videoPath,
          fps,
          teamAssignmentInterval,
        });

        if (ack) {
          ack({ status: 'started' });
        }

        // Execute streaming orchestrator and emit frames sequentially
        const result = await analyzeVideoStreaming(
          videoPath,
          fps,
          teamAssignmentInterval,
          (trackedFrame: Frame) => {
            socket.emit('frame_processed', trackedFrame);
          },
          abortController.signal,
        );

        // Notify client when processing is complete
        socket.emit('analysis_complete', {
          sessionId: result.sessionId,
          totalFrames: result.totalFrames,
        });

        logger.success('AnalyzeSocket', 'Streaming analysis completed', {
          socketId: socket.id,
          sessionId: result.sessionId,
        });
      } catch (err: unknown) {
        const errorMessage =
          err instanceof HttpError
            ? err.message
            : (err as Error).message ||
              'An unexpected error occurred during video analysis.';

        logger.error('AnalyzeSocket', 'Video analysis failed', {
          socketId: socket.id,
          error: errorMessage,
        });

        socket.emit('analysis_error', { error: errorMessage });

        if (ack) {
          ack({ status: 'error', error: errorMessage });
        }
      }
    },
  );
}