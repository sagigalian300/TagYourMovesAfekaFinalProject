/**
 * @fileoverview Shared request parameter validation utilities.
 * Ensures consistent input parsing and bounds checking across HTTP controllers
 * and Socket.IO event handlers.
 */

import { config } from '../config';
import { HttpError } from '../middlewares/error.middleware';

/**
 * Parses and validates the requested extraction frame rate.
 *
 * @param rawFps Raw FPS value provided in request parameters or WebSocket payload.
 * @return Validated integer frame rate within configured bounds.
 * @throws HttpError If the provided FPS value is not a valid integer or exceeds maxFps.
 */
export function parseTargetFps(rawFps: unknown): number {
  if (rawFps === undefined || rawFps === null || rawFps === '') {
    return config.pipeline.defaultFps;
  }

  const parsed = Number(rawFps);
  if (
    !Number.isInteger(parsed) ||
    parsed < 1 ||
    parsed > config.pipeline.maxFps
  ) {
    throw new HttpError(
      400,
      `Invalid 'fps' parameter. Expected an integer between 1 and ${config.pipeline.maxFps}.`,
    );
  }

  return parsed;
}

/**
 * Parses and validates the team assignment interval parameter.
 *
 * @param rawInterval Raw interval value provided in request parameters or WebSocket payload.
 * @return Validated non-negative integer frame interval.
 */
export function parseTeamAssignmentInterval(rawInterval: unknown): number {
  if (
    rawInterval === undefined ||
    rawInterval === null ||
    rawInterval === ''
  ) {
    return 0;
  }

  const parsed = Number(rawInterval);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : 0;
}