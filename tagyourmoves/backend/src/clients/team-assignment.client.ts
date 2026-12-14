/**
 * @fileoverview HTTP client for communicating with the stateless
 * team-assignment FastAPI microservice.
 */

import axios from 'axios';
import FormData from 'form-data';
import fs from 'fs';
import path from 'path';
import { config } from '../config';
import { Frame } from '../types';

const teamAssignmentHttp = axios.create({
  baseURL: config.services.teamAssignmentUrl,
  timeout: config.pipeline.requestTimeoutMs,
  maxBodyLength: Infinity,
  maxContentLength: Infinity,
});

/**
 * Sends a frame image along with its detected objects to the team-assignment
 * service to assign team identifiers to players.
 *
 * @param imagePath Absolute filesystem path to the extracted frame image.
 * @param frame The Frame object populated by the object-detection service.
 * @return A promise resolving to the Frame enriched with player team assignments.
 */
export async function assignPlayerTeams(
  imagePath: string,
  frame: Frame,
): Promise<Frame> {
  const form = new FormData();
  form.append(
    'image',
    fs.createReadStream(imagePath),
    path.basename(imagePath),
  );
  form.append('frame_data', JSON.stringify(frame));

  const response = await teamAssignmentHttp.post<Frame>(
    '/assign-teams',
    form,
    {
      headers: form.getHeaders(),
    },
  );

  return {
    ...response.data,
    frame_number: frame.frame_number,
    timestamp_ms: frame.timestamp_ms,
    ball: response.data.ball ?? null,
    rims: response.data.rims ?? [],
    players: response.data.players ?? [],
  };
}