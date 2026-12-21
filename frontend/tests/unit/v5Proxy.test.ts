// @vitest-environment node
import { createServer as httpServer } from 'node:http';
import { once } from 'node:events';
import type { AddressInfo } from 'node:net';
import { createServer, resolveConfig } from 'vite';
import { describe, it, expect } from 'vitest';
import { developmentProxy } from '../../v5Proxy';

describe('V5 dev proxy', () => {
  it('ignores generic application ports and defaults to V5', () => {
    expect(developmentProxy({ APP_PORT: '18181', CDP_APP_PORT: '18181' })['/api'].target)
      .toBe('https://127.0.0.1:28181');
  });
  it('supports the explicit Preview origin and validates the forwarded origin', () => {
    const env = { CDP_DEV_API: 'https://LOCALHOST:28181/', CDP_DEV_API_INSECURE_TLS: '1' };
    expect(developmentProxy(env)['/api']).toMatchObject({
      target: 'https://localhost:28181', secure: false, headers: { origin: 'https://localhost:28181' },
    });
    expect(() => developmentProxy({ ...env, CDP_DEV_API_ORIGIN: 'http://localhost:18181' })).toThrow(/V4/);
  });
  it.each(['http://localhost.:18181', 'http://127.1:18181', 'http://localhost:018181',
    'http://host.docker.internal:18181', 'http://[::1]:18181', 'http://cdp-api-1',
    'http://gateway.docker.internal:18181', 'http://192.168.1.1:18181',
    'file:///tmp', 'broken', 'https://user:pass@host', 'https://host/api', ''])(
    'rejects %s', (url) => expect(() => developmentProxy({ CDP_DEV_API: url })).toThrow(/CDP_DEV_API/));

  it('resolves the protected entry on ordinary Vite startup', async () => {
    const config = await resolveConfig({}, 'serve');
    expect(config.configFile).toMatch(/vite\.config\.mjs$/);
    expect(config.server.proxy?.['/api']).toMatchObject({ target: 'https://127.0.0.1:28181' });
  });

  it('keeps one matching Host and Origin on browser POSTs routed to a different service address', async () => {
    const mock = httpServer((req, res) => res.end(JSON.stringify({
      host: req.headersDistinct.host, origin: req.headersDistinct.origin, csrf: req.headersDistinct['x-cdp-csrf'],
    })));
    mock.listen(0, '127.0.0.1');
    await once(mock, 'listening');
    const proxy = developmentProxy({
      CDP_DEV_API: 'http://127.0.0.1:' + (mock.address() as AddressInfo).port,
      CDP_DEV_API_ORIGIN: 'https://127.0.0.1:28181',
    });
    expect(proxy['/api'].secure).toBe(true);
    const server = await createServer({ configFile: false, logLevel: 'silent',
      server: { host: '127.0.0.1', port: 0, watch: null, proxy },
      optimizeDeps: { noDiscovery: true } });
    try {
      await server.listen();
      const response = await fetch(server.resolvedUrls!.local[0] + 'api/auth/login', {
        method: 'POST', headers: { Origin: 'https://127.0.0.1:25173', 'X-CDP-CSRF': '1' },
      });
      expect(await response.json()).toEqual({
        host: ['127.0.0.1:28181'], origin: ['https://127.0.0.1:28181'], csrf: ['1'],
      });
    } finally {
      await server.close();
      mock.close();
    }
  });

  it('proxies to a dedicated mock and fails when it goes away', async () => {
    const mock = httpServer((_, res) => res.end('isolated'));
    mock.listen(0, '127.0.0.1');
    await once(mock, 'listening');
    const target = 'http://127.0.0.1:' + (mock.address() as AddressInfo).port;
    const server = await createServer({ configFile: false, logLevel: 'silent',
      server: { host: '127.0.0.1', port: 0, watch: null, proxy: developmentProxy({ CDP_DEV_API: target }) },
      optimizeDeps: { noDiscovery: true } });
    try {
      await server.listen();
      const url = 'http://127.0.0.1:' + (server.httpServer!.address() as AddressInfo).port + '/api/test';
      expect(await (await fetch(url)).text()).toBe('isolated');
      mock.close();
      await once(mock, 'close');
      expect((await fetch(url)).status).toBeGreaterThanOrEqual(500);
    } finally {
      if (mock.listening) mock.close();
      await server.close();
    }
  });
});
