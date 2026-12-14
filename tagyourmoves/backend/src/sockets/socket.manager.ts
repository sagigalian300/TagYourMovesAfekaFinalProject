/**
 * @fileoverview Socket.IO manager initializing the WebSocket server.
 * Attaches Socket.IO to the HTTP server instance, configures CORS,
 * and binds domain event handlers on client connection.
 */

import { Server as HttpServer } from 'http';
import { Server, ServerOptions, Socket } from 'socket.io';
import { logger } from '../utils/logger';
import { registerAnalyzeHandlers } from './handlers/analyze.handler';

let ioInstance: Server | null = null;

/**
 * Initializes the global Socket.IO server attached to an existing HTTP server.
 *
 * @param httpServer Node.js HTTP server instance.
 * @return Configured Socket.IO server instance.
 */
export function initializeSocketManager(httpServer: HttpServer): Server {
  const options: Partial<ServerOptions> = {
    cors: {
      origin: '*',
      methods: ['GET', 'POST'],
    },
  };

  const io = new Server(httpServer, options);
  ioInstance = io;

  io.on('connection', (socket: Socket) => {
    logger.info('SocketManager', `New WebSocket client connected: ${socket.id}`);

    // Register module-specific socket event handlers
    registerAnalyzeHandlers(socket);

    socket.on('disconnect', (reason: string) => {
      logger.info(
        'SocketManager',
        `Client disconnected: ${socket.id} (Reason: ${reason})`,
      );
    });
  });

  logger.success('SocketManager', 'Socket.IO engine successfully initialized');
  return io;
}

/**
 * Retrieves the active Socket.IO server singleton instance.
 *
 * @return Active Socket.IO server instance.
 * @throws Error If Socket.IO manager has not been initialized.
 */
export function getIO(): Server {
  if (!ioInstance) {
    throw new Error('Socket.IO instance has not been initialized yet.');
  }
  return ioInstance;
}