/**
 * NeuroVIST v3 Chrome WebSerial Hardware Bridge (OpenVIST 100 Hz DIY Rig Protocol)
 *
 * Implements the 115,200 baud newline-delimited JSON serial protocol:
 *   RX (Rig -> Sim, 100 Hz):
 *     {"wire_mm":0.42,"deg":3.5,"mc_mm":0.0,"syr_ml":0.0,"fluoro":true,"dsa":false,"bgc":false,"asp":false,"stent":false}\n
 *   TX (Sim -> Rig, throttled <= 30 Hz):
 *     {"brake_force_n":2.4,"wall_buzz":false}\n
 *
 * Gracefully handles missing `navigator.serial` (Firefox, Safari, Node/Vitest) and user cancellation.
 */

export interface DiyRigPacket {
  wire_mm: number;
  deg: number;
  mc_mm: number;
  syr_ml: number;
  fluoro: boolean;
  dsa: boolean;
  bgc?: boolean;
  asp?: boolean;
  stent?: boolean;
}

export interface WebSerialRigHandle {
  readonly connected: boolean;
  readonly portLabel: string;
  disconnect: () => Promise<void>;
  sendHaptics: (brakeForceN: number, wallBuzz: boolean) => void;
}

// Minimal local WebSerial types (browser tsconfig ships no @types/w3c-web-serial)
interface SerialPortInfoLike {
  usbVendorId?: number;
  usbProductId?: number;
}

interface SerialPortLike {
  open: (options: { baudRate: number; dataBits?: number; stopBits?: number; parity?: string }) => Promise<void>;
  close: () => Promise<void>;
  getInfo?: () => SerialPortInfoLike;
  readable: ReadableStream<Uint8Array> | null;
  writable: WritableStream<Uint8Array> | null;
}

interface NavigatorSerialLike {
  requestPort: () => Promise<SerialPortLike>;
}

const DEFAULT_BAUD_RATE = 115200;
const HAPTICS_MIN_INTERVAL_MS = 34; // <= ~29.4 Hz throttled TX

/**
 * Returns true when running in a browser context supporting Chrome/Edge WebSerial (`navigator.serial`).
 */
export function isWebSerialSupported(): boolean {
  if (typeof navigator === 'undefined') return false;
  const nav = navigator as unknown as { serial?: Partial<NavigatorSerialLike> };
  return typeof nav.serial?.requestPort === 'function';
}

function asFiniteNumber(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function asOptionalBoolean(v: unknown): boolean | undefined {
  if (typeof v === 'boolean') return v;
  if (v === 1) return true;
  if (v === 0) return false;
  return undefined;
}

/**
 * Parses a single newline-delimited JSON packet from the OpenVIST DIY hardware rig.
 * Returns `null` for blank, partial, or malformed lines (such as a truncated initial serial line).
 */
export function parseDiyRigLine(rawLine: string): DiyRigPacket | null {
  const trimmed = rawLine.trim();
  if (!trimmed || !trimmed.startsWith('{') || !trimmed.endsWith('}')) {
    return null;
  }
  try {
    const obj = JSON.parse(trimmed) as Record<string, unknown>;
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
      return null;
    }

    // Require at least one recognized rig telemetry field so arbitrary JSON noise is ignored
    const hasKnownField =
      'wire_mm' in obj ||
      'deg' in obj ||
      'mc_mm' in obj ||
      'syr_ml' in obj ||
      'fluoro' in obj ||
      'dsa' in obj;
    if (!hasKnownField) return null;

    const pkt: DiyRigPacket = {
      wire_mm: asFiniteNumber(obj.wire_mm, 0),
      deg: asFiniteNumber(obj.deg, 0),
      mc_mm: asFiniteNumber(obj.mc_mm, 0),
      syr_ml: asFiniteNumber(obj.syr_ml, 0),
      fluoro: Boolean(obj.fluoro),
      dsa: Boolean(obj.dsa),
    };

    const bgc = asOptionalBoolean(obj.bgc);
    const asp = asOptionalBoolean(obj.asp);
    const stent = asOptionalBoolean(obj.stent);
    if (bgc !== undefined) pkt.bgc = bgc;
    if (asp !== undefined) pkt.asp = asp;
    if (stent !== undefined) pkt.stent = stent;

    return pkt;
  } catch {
    return null;
  }
}

/**
 * Formats a throttled TX haptics command line for the DIY rig microcontroller.
 */
export function formatHapticsCommand(brakeForceN: number, wallBuzz: boolean): string {
  const safeForce = Number.isFinite(brakeForceN)
    ? Math.round(Math.max(0, Math.min(25, brakeForceN)) * 10) / 10
    : 0;
  return `{"brake_force_n":${safeForce},"wall_buzz":${Boolean(wallBuzz)}}\n`;
}

/**
 * Stateful line-buffered chunk splitter for streaming WebSerial RX chunks.
 * Ignores malformed/partial lines and prevents unbounded buffer growth if noise arrives without `\n`.
 */
export class SerialLineBuffer {
  private buffer = '';

  pushChunk(chunk: string): DiyRigPacket[] {
    this.buffer += chunk;
    if (this.buffer.length > 4096) {
      // Discard runaway garbage without newline
      this.buffer = this.buffer.slice(-512);
    }
    const packets: DiyRigPacket[] = [];
    let nlIdx = this.buffer.indexOf('\n');
    while (nlIdx !== -1) {
      const line = this.buffer.slice(0, nlIdx);
      this.buffer = this.buffer.slice(nlIdx + 1);
      const parsed = parseDiyRigLine(line);
      if (parsed) packets.push(parsed);
      nlIdx = this.buffer.indexOf('\n');
    }
    return packets;
  }

  reset(): void {
    this.buffer = '';
  }
}

function describeSerialPort(port: SerialPortLike): string {
  try {
    const info = port.getInfo?.();
    if (info?.usbVendorId !== undefined && info?.usbProductId !== undefined) {
      const vid = info.usbVendorId.toString(16).padStart(4, '0').toUpperCase();
      const pid = info.usbProductId.toString(16).padStart(4, '0').toUpperCase();
      return `OpenVIST USB (${vid}:${pid})`;
    }
  } catch {
    // ignore
  }
  return 'OpenVIST USB Serial (115200 baud)';
}

/**
 * Prompts the user to select a USB serial port via Chrome WebSerial, opens it at 115,200 baud,
 * streams parsed 100 Hz `DiyRigPacket` messages to `onPacket`, and provides throttled (<= 30 Hz)
 * haptic feedback output via `handle.sendHaptics(...)`.
 */
export async function connectWebSerialRig(
  onPacket: (pkt: DiyRigPacket) => void,
  onDisconnect?: () => void
): Promise<WebSerialRigHandle> {
  if (!isWebSerialSupported()) {
    throw new Error('WebSerial is not supported in this browser (requires Chrome or Edge over HTTPS/localhost).');
  }

  const nav = navigator as unknown as { serial: NavigatorSerialLike };
  const port = await nav.serial.requestPort();
  await port.open({ baudRate: DEFAULT_BAUD_RATE, dataBits: 8, stopBits: 1, parity: 'none' });

  const portLabel = describeSerialPort(port);
  let isConnected = true;
  let disconnectNotified = false;
  let lastTxMs = 0;
  let txBusy = false;

  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const lineBuffer = new SerialLineBuffer();

  const reader = port.readable ? port.readable.getReader() : null;
  const writer = port.writable ? port.writable.getWriter() : null;

  const notifyDisconnectOnce = () => {
    if (!disconnectNotified) {
      disconnectNotified = true;
      isConnected = false;
      onDisconnect?.();
    }
  };

  const cleanup = async (): Promise<void> => {
    isConnected = false;
    try {
      if (reader) {
        await reader.cancel().catch(() => undefined);
        reader.releaseLock();
      }
    } catch {
      // ignore
    }
    try {
      if (writer) {
        // Send zero-brake safe release before closing
        await writer.write(encoder.encode(formatHapticsCommand(0, false))).catch(() => undefined);
        writer.releaseLock();
      }
    } catch {
      // ignore
    }
    try {
      await port.close();
    } catch {
      // ignore
    }
    notifyDisconnectOnce();
  };

  // Start background RX read loop
  if (reader) {
    void (async () => {
      try {
        while (isConnected) {
          const { value, done } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            const text = decoder.decode(value, { stream: true });
            const packets = lineBuffer.pushChunk(text);
            for (const pkt of packets) {
              if (!isConnected) break;
              onPacket(pkt);
            }
          }
        }
      } catch {
        // Port unplugged or cancelled
      } finally {
        await cleanup();
      }
    })();
  }

  const sendHaptics = (brakeForceN: number, wallBuzz: boolean): void => {
    if (!isConnected || !writer || txBusy) return;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (now - lastTxMs < HAPTICS_MIN_INTERVAL_MS) return;
    lastTxMs = now;
    txBusy = true;

    const payload = encoder.encode(formatHapticsCommand(brakeForceN, wallBuzz));
    void writer
      .write(payload)
      .catch(() => {
        // Ignore transient write errors; RX loop handles disconnect cleanup
      })
      .finally(() => {
        txBusy = false;
      });
  };

  return {
    get connected() {
      return isConnected;
    },
    get portLabel() {
      return portLabel;
    },
    disconnect: cleanup,
    sendHaptics,
  };
}
