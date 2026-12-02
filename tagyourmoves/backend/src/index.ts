/**
 * @fileoverview Application entry point for the Tag Your Moves orchestrator
 * server. Configures Express middlewares, mounts API routes, initializes the
 * Socket.IO manager for real-time WebSocket communication, and starts the HTTP listener.
 */

import cors from 'cors';
import express, { Request, Response } from 'express';
import { createServer } from 'http';
import { config } from './config';
import { errorHandler } from './middlewares/error.middleware';
import { analyzeRouter } from './routes/analyze.routes';
import { initializeSocketManager } from './sockets/socket.manager';
import { logger } from './utils/logger';

const app = express();
const httpServer = createServer(app);

// Initialize Socket.IO engine attached to the HTTP server
initializeSocketManager(httpServer);

app.use(cors());
app.use(express.json());

/**
 * GET /health
 * Lightweight liveness check for container orchestration and local monitoring.
 */
app.get('/health', (_req: Request, res: Response) => {
  res.status(200).json({ status: 'ok' });
});

app.use('/api/analyze', analyzeRouter);

app.use(errorHandler);

httpServer.listen(config.port, () => {
  logger.info('Backend', `Listening on port ${config.port}`);
  logger.info('Backend', `using concurrency limit of ${config.pipeline.concurrencyLimit}`);
  logger.info('Backend', `Detection service:        ${config.services.detectionUrl}`);
  logger.info('Backend', `Signature service:        ${config.services.signatureUrl}`);
  logger.info('Backend', `Tracker service:          ${config.services.trackerUrl}`);
  logger.info('Backend', `TeamAssignment service:   ${config.services.teamAssignmentUrl}`);
});