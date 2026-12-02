/**
 * @fileoverview HTTP controller for video file uploads.
 * Handles multipart file reception via multer and returns the absolute server path.
 */

import { NextFunction, Request, Response } from 'express';
import { HttpError } from '../middlewares/error.middleware';
import { logger } from '../utils/logger';

/**
 * Handles POST requests for uploading video files.
 *
 * @param req Express request containing the uploaded video file.
 * @param res Express response returning the assigned server file path.
 * @param next Express next function.
 */
export async function handleUploadVideo(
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

    logger.success('UploadController', `Video file uploaded successfully`, {
      originalName: req.file.originalname,
      serverPath: req.file.path,
    });

    res.status(200).json({
      videoPath: req.file.path,
    });
  } catch (err) {
    next(err);
  }
}