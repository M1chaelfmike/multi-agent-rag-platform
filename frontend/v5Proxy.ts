import type { ProxyOptions } from 'vite';

function origin(value: string, field: string) {
  let url: URL;
  try {
    url = new URL(value);
    if (!/^https?:\/\//i.test(value.trim()) || /[\\?#@]/.test(value) ||
        !['http:', 'https:'].includes(url.protocol) || url.pathname !== '/' ||
        url.username || url.password || url.port === '0') throw new Error();
  } catch {
    throw new Error(field + ' must be an HTTP(S) origin without credentials, path, query or fragment');
  }
  // Reserve the V4 port even via DNS aliases or LAN IPs.
  const host = url.hostname.toLowerCase().replace(/\.+$/, '');
  if (url.port === '18181' || host === 'cdp-api-1') {
    throw new Error(field + ' targets V4 production. Set CDP_DEV_API to the V5 API (local HTTPS port 28181).');
  }
  return url.origin;
}

export function developmentProxy(env: NodeJS.ProcessEnv): Record<string, ProxyOptions> {
  const target = origin(env.CDP_DEV_API ?? 'https://127.0.0.1:28181', 'CDP_DEV_API');
  const consoleOrigin = origin(env.CDP_DEV_API_ORIGIN ?? target, 'CDP_DEV_API_ORIGIN');
  const proxy: ProxyOptions = {
    // The API compares Origin with the HTTPS Host, even when Docker DNS routes the connection.
    target, changeOrigin: false, followRedirects: false,
    secure: env.CDP_DEV_API_INSECURE_TLS !== '1',
    headers: { host: new URL(consoleOrigin).host, origin: consoleOrigin },
  };
  return { '/api': proxy, '/health': proxy, '/docs': proxy, '/openapi.json': proxy };
}
