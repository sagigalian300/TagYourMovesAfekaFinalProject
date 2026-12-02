// backend/src/utils/logger.ts

type LogLevel = 'INFO' | 'SUCCESS' | 'WARN' | 'ERROR';

const COLORS = {
  RESET: '\x1b[0m',
  INFO: '\x1b[36m',    // Cyan
  SUCCESS: '\x1b[32m', // Green
  WARN: '\x1b[33m',    // Yellow
  ERROR: '\x1b[31m',   // Red
  GRAY: '\x1b[90m',    // Gray for timestamps
};

function formatTimestamp(): string {
  return new Date().toISOString().replace('T', ' ').substring(0, 19);
}

function log(level: LogLevel, context: string, message: string, meta?: unknown) {
  const time = `${COLORS.GRAY}[${formatTimestamp()}]${COLORS.RESET}`;
  const color = COLORS[level];
  const prefix = `${color}[${level.padEnd(7)}]${COLORS.RESET}`;
  const ctx = `${COLORS.GRAY}[${context}]${COLORS.RESET}`;

  if (meta !== undefined) {
    console.log(`${time} ${prefix} ${ctx} ${message}`, meta);
  } else {
    console.log(`${time} ${prefix} ${ctx} ${message}`);
  }
}

export const logger = {
  info: (context: string, message: string, meta?: unknown) =>
    log('INFO', context, message, meta),

  success: (context: string, message: string, meta?: unknown) =>
    log('SUCCESS', context, message, meta),

  warn: (context: string, message: string, meta?: unknown) =>
    log('WARN', context, message, meta),

  error: (context: string, message: string, meta?: unknown) =>
    log('ERROR', context, message, meta),
};